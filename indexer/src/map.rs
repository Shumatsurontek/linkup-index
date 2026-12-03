//! The topic map: articles grouped by what they are about, and where to draw each of them.
//!
//!     vectors (embed.rs) -> clusters (seeded k-means on the sphere) -> a 2D position per article
//!
//! Written to data/snapshot/map.jsonl (one line per article) and map.json (the clusters and how
//! they were made). Nothing here is random at run time: the seed is a constant, so the same
//! vectors always give the same map.
//!
//! The layout is a drawing, not a measurement. Clusters are placed by the two main directions
//! in which their centres differ, then moved apart until their discs do not overlap; inside a
//! disc, articles are placed by the two main directions in which that cluster's articles
//! differ. Two discs being neighbours says their topics are close; distances are not to scale.
//!
//! `--assign` places the articles that arrived since the map was made, each in the cluster whose
//! centre is nearest, without moving any article already placed.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::thread;
use std::time::Instant;

use serde_json::{Value, json};

use crate::embed;
use crate::store::{self, Fail, Paths, text};

/// Clusters asked for on a corpus large enough. 24 on some 800 articles is about 33 articles a
/// topic: few enough to name each one, enough to separate a week of news.
const CLUSTERS: usize = 24;
/// A larger corpus gets more topics, one per this many articles, up to MAX_TOPICS: beyond that
/// a map is not read. What a topic holds past that is shown by its sub-topics.
const MEAN_TOPIC_SIZE: usize = 33;
const MAX_TOPICS: usize = 48;
/// A topic large enough is cut again, into one sub-topic per this many articles, at most MAX_SUBTOPICS.
const SUBTOPIC_MEAN_SIZE: usize = 40;
const MAX_SUBTOPICS: usize = 12;
// What is written about each topic for someone inspecting it.
/// `--neighbours` without `--of-queries` compares every article with every other.
const MAX_ALL_PAIRS_ARTICLES: usize = 20_000;
const DETAIL_WORDS: usize = 12;
const DETAIL_ARTICLES: usize = 10; // the closest to the centre, and the furthest: the likely misfits
const DETAIL_SOURCES: usize = 6;
const NEAREST_TOPICS: usize = 3;
/// A corpus too small for that gets fewer: never fewer than this many articles per cluster on average.
const MIN_MEAN_CLUSTER_SIZE: usize = 4;
const SEED: u64 = 20261203;
const KMEANS_MAX_ITERATIONS: usize = 100;
const POWER_ITERATIONS: usize = 200;
/// Passes of the step that moves overlapping discs apart. It stops earlier when nothing overlaps.
const SEPARATION_PASSES: usize = 2000;
/// Half-width of the square the cluster centres start in, before they are moved apart. The discs
/// cover about 2.5 units of area in all: a square of side 3.6 leaves them room to settle.
const START_HALF_WIDTH: f64 = 1.8;
/// Passes during which the discs are also drawn towards the middle, and by how much each time.
const PACKING_PASSES: usize = 300;
const PACKING_PULL: f64 = 0.02;
/// Disc radius of a cluster holding every article; a cluster's disc has an area proportional to its size.
const RADIUS: f64 = 0.9;
/// Space left between two discs, in the same unit.
const DISC_GAP: f64 = 0.06;
const LABEL_WORDS: usize = 3;
/// Shorter words are mostly articles and pronouns, in English and in French; none names a topic.
const LABEL_MIN_LETTERS: usize = 4;

pub struct Options {
    pub source: String,
    /// Place new articles in the existing map instead of making a new one.
    pub assign: bool,
    /// Write each article's K nearest articles (for `map-bench`) instead of making a map.
    pub neighbours: Option<usize>,
    /// With `neighbours`: the K nearest articles of each text embedded with `embed --texts`, instead.
    pub of_queries: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(vector: &mut [f64]) -> bool {
    let norm = dot(vector, vector).sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return false;
    }
    vector.iter_mut().for_each(|x| *x /= norm);
    true
}

/// Index of the centre most similar to `vector`; the lower index on a tie.
fn nearest(centres: &[Vec<f64>], vector: &[f64]) -> (usize, f64) {
    let mut best = (0, f64::NEG_INFINITY);
    for (index, centre) in centres.iter().enumerate() {
        let similarity = dot(centre, vector);
        if similarity > best.1 {
            best = (index, similarity);
        }
    }
    best
}

/// `work` on every item, on every core, results in the items' order: the same answer as a plain
/// loop, sooner. The stage's large loops (a vector against every centre, a question against
/// every article) go through here.
fn in_parallel<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let workers = thread::available_parallelism().map(usize::from).unwrap_or(1);
    let chunk = items.len().div_ceil(workers).max(1);
    thread::scope(|scope| {
        let handles: Vec<_> = items.chunks(chunk).map(|part| scope.spawn(|| part.iter().map(&work).collect::<Vec<R>>())).collect();
        handles.into_iter().flat_map(|handle| handle.join().expect("a map worker panicked")).collect()
    })
}

/// Seeded k-means on unit vectors (cosine). Returns (cluster of each vector, centres, iterations, converged).
fn kmeans(vectors: &[Vec<f64>], k: usize, seed: u64) -> (Vec<usize>, Vec<Vec<f64>>, usize, bool) {
    assert!(k >= 1 && k <= vectors.len());
    let mut rng = fastrand::Rng::with_seed(seed);
    // k-means++: each next centre is drawn far from the ones already chosen.
    let mut centres: Vec<Vec<f64>> = vec![vectors[rng.usize(..vectors.len())].clone()];
    // How like its nearest chosen centre each vector is: updated with each new centre, not recomputed against all of them.
    let mut likeness: Vec<f64> = vec![f64::NEG_INFINITY; vectors.len()];
    while centres.len() < k {
        let newest = centres.last().expect("one centre is chosen before the loop");
        likeness.iter_mut().zip(vectors).for_each(|(best, vector)| *best = best.max(dot(newest, vector)));
        let distances: Vec<f64> = likeness.iter().map(|best| (1.0 - best).max(0.0).powi(2)).collect();
        let total: f64 = distances.iter().sum();
        let mut target = rng.f64() * total;
        let mut chosen = distances.iter().position(|d| *d > 0.0).unwrap_or(0);
        for (index, distance) in distances.iter().enumerate() {
            if *distance > 0.0 {
                chosen = index;
                if target < *distance {
                    break;
                }
                target -= distance;
            }
        }
        centres.push(vectors[chosen].clone());
    }
    let mut assignment = vec![usize::MAX; vectors.len()];
    for iteration in 1..=KMEANS_MAX_ITERATIONS {
        let next: Vec<usize> = in_parallel(vectors, |vector| nearest(&centres, vector).0);
        let moved = next != assignment;
        assignment = next;
        if !moved {
            return (assignment, centres, iteration, true);
        }
        let dims = vectors[0].len();
        let mut sums = vec![vec![0.0; dims]; k];
        for (vector, cluster) in vectors.iter().zip(&assignment) {
            sums[*cluster].iter_mut().zip(vector).for_each(|(sum, x)| *sum += x);
        }
        for (cluster, sum) in sums.iter_mut().enumerate() {
            if unit(sum) {
                centres[cluster] = sum.clone();
            } else {
                // A cluster nobody chose restarts on the article its own cluster fits worst.
                let worst = (0..vectors.len()).min_by(|a, b| dot(&centres[assignment[*a]], &vectors[*a]).total_cmp(&dot(&centres[assignment[*b]], &vectors[*b]))).expect("vectors is not empty");
                centres[cluster] = vectors[worst].clone();
            }
        }
    }
    (assignment, centres, KMEANS_MAX_ITERATIONS, false)
}

/// The two directions along which `rows` (already centred) vary most, by power iteration.
/// Deterministic: fixed start, fixed number of passes, sign fixed by the largest component.
fn principal_axes(rows: &[Vec<f64>], dims: usize) -> [Vec<f64>; 2] {
    let mut axes = [vec![0.0; dims], vec![0.0; dims]];
    for index in 0..2 {
        let mut axis: Vec<f64> = (0..dims).map(|d| 1.0 + ((d * (index + 2)) % 7) as f64 * 0.1).collect();
        let found_before: Vec<Vec<f64>> = axes[..index].to_vec();
        let against = |axis: &mut Vec<f64>| {
            for previous in &found_before {
                let overlap = dot(previous, axis);
                axis.iter_mut().zip(previous).for_each(|(x, p)| *x -= overlap * p);
            }
        };
        against(&mut axis);
        if !unit(&mut axis) {
            continue;
        }
        let mut found = true;
        for _ in 0..POWER_ITERATIONS {
            // axis <- rows^T (rows . axis): one step towards the direction of largest variance.
            let mut next = vec![0.0; dims];
            for row in rows {
                let weight = dot(row, &axis);
                next.iter_mut().zip(row).for_each(|(x, r)| *x += weight * r);
            }
            against(&mut next);
            if !unit(&mut next) {
                found = false; // no variance left in this direction (fewer than three distinct rows)
                break;
            }
            axis = next;
        }
        if found {
            let largest = axis.iter().cloned().fold(0.0f64, |best, x| if x.abs() > best.abs() { x } else { best });
            if largest < 0.0 {
                axis.iter_mut().for_each(|x| *x = -*x);
            }
            axes[index] = axis;
        }
    }
    axes
}

fn centred(rows: &[&Vec<f64>], centre: &[f64]) -> Vec<Vec<f64>> {
    rows.iter().map(|row| row.iter().zip(centre).map(|(x, c)| x - c).collect()).collect()
}

fn round(value: f64) -> f64 {
    (value * 1e4).round() / 1e4
}

/// Packs the discs: for a fixed number of passes every disc is drawn a little towards the
/// middle and overlapping discs are pushed apart, so that the map has no empty quarter because
/// one topic sits far from the rest; then overlaps alone are resolved until none is left or the
/// passes run out. Returns whether no two discs overlap at the end.
fn separate(positions: &mut [[f64; 2]], radii: &[f64]) -> bool {
    let total: f64 = radii.iter().map(|r| r * r).sum::<f64>().max(1e-12);
    for pass in 0..(PACKING_PASSES + SEPARATION_PASSES) {
        let packing = pass < PACKING_PASSES;
        if packing {
            // Towards the centre of the discs, weighted by area: the map stays where its articles are.
            let middle = [0, 1].map(|axis| positions.iter().zip(radii).map(|(p, r)| p[axis] * r * r).sum::<f64>() / total);
            for position in positions.iter_mut() {
                position[0] -= (position[0] - middle[0]) * PACKING_PULL;
                position[1] -= (position[1] - middle[1]) * PACKING_PULL;
            }
        }
        let mut moved = false;
        for i in 0..positions.len() {
            for j in (i + 1)..positions.len() {
                let (dx, dy) = (positions[j][0] - positions[i][0], positions[j][1] - positions[i][1]);
                let distance = (dx * dx + dy * dy).sqrt();
                let wanted = radii[i] + radii[j] + DISC_GAP;
                if distance < wanted - 1e-9 {
                    // (the margin keeps two discs already pushed to exactly `wanted` from being moved for ever by rounding)
                    // Two centres on the same point part along a direction that depends only on their rank.
                    let (ux, uy) = if distance > 1e-9 { (dx / distance, dy / distance) } else { let angle = (i * 31 + j * 17) as f64; (angle.cos(), angle.sin()) };
                    let push = (wanted - distance) / 2.0;
                    positions[i][0] -= ux * push;
                    positions[i][1] -= uy * push;
                    positions[j][0] += ux * push;
                    positions[j][1] += uy * push;
                    moved = true;
                }
            }
        }
        if !moved && !packing {
            return true;
        }
    }
    false
}

/// The words that say what a cluster is about: frequent in its titles, absent from most others.
/// No stop-word list: a word found in every cluster scores nothing, in any language.
fn labels(titles: &[Vec<String>], assignment: &[usize], k: usize) -> Vec<Vec<String>> {
    specific_words(titles, assignment, k, LABEL_WORDS).into_iter().map(|words| words.into_iter().map(|(word, _)| word).collect()).collect()
}

/// For each cluster, its `take` most specific title words, each with the number of the
/// cluster's titles it is in.
fn specific_words(titles: &[Vec<String>], assignment: &[usize], k: usize, take: usize) -> Vec<Vec<(String, usize)>> {
    let mut counts: Vec<HashMap<&str, f64>> = vec![HashMap::new(); k];
    for (words, cluster) in titles.iter().zip(assignment) {
        for word in words.iter().collect::<HashSet<_>>() {
            *counts[*cluster].entry(word.as_str()).or_default() += 1.0; // once per title: one long headline does not name a cluster
        }
    }
    let mut spread: HashMap<&str, f64> = HashMap::new();
    for cluster in &counts {
        for word in cluster.keys() {
            *spread.entry(word).or_default() += 1.0;
        }
    }
    // With a single cluster there is nothing to be specific against: its most frequent words name it.
    let specific = |word: &str| if k == 1 { 1.0 } else { (k as f64 / spread[word]).ln() };
    counts
        .iter()
        .map(|cluster| {
            // A word must head at least two titles of the cluster: one headline does not name a topic.
            let mut scored: Vec<(&str, f64)> = cluster.iter().filter(|(_, count)| **count >= 2.0).map(|(word, count)| (*word, count * specific(word))).filter(|(_, score)| *score > 0.0).collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
            scored.into_iter().take(take).map(|(word, _)| (word.to_string(), cluster[word] as usize)).collect()
        })
        .collect()
}

fn title_words(article: &Value) -> Vec<String> {
    text(article, "title").split(|c: char| !c.is_alphanumeric()).filter(|word| word.chars().count() >= LABEL_MIN_LETTERS && !word.chars().all(char::is_numeric)).map(str::to_lowercase).collect()
}

/// Where an article goes inside its cluster's disc: along the cluster's two own directions,
/// scaled so the article that differs most sits on the rim. One that differs more than any
/// seen when the map was made (assign) is held on the rim.
fn place(vector: &[f64], centre: &[f64], axes: &[Vec<f64>; 2], reach: f64, position: [f64; 2], radius: f64) -> [f64; 2] {
    let offset: Vec<f64> = vector.iter().zip(centre).map(|(x, c)| x - c).collect();
    let (mut x, mut y) = (dot(&offset, &axes[0]), dot(&offset, &axes[1]));
    let length = (x * x + y * y).sqrt();
    let scale = if reach > 1e-12 { radius / reach * (reach / length.max(reach)).min(1.0) } else { 0.0 };
    x *= scale;
    y *= scale;
    [position[0] + x, position[1] + y]
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().map(|items| items.iter().filter_map(Value::as_f64).collect()).unwrap_or_default()
}

pub fn run(paths: &Paths, options: &Options) -> Result<Value, Fail> {
    let started = Instant::now();
    let (snapshot_id, articles) = store::load_articles(paths)?;
    let source = options.source.as_str();
    let (ids, vectors, digest, missing) = embed::load(paths, source, &articles)?;
    if vectors.is_empty() {
        return Err(Fail::unavailable(format!("no article of this corpus has a vector for {source}")));
    }
    let slug = embed::slug(source);

    if let (Some(k), true) = (options.neighbours, options.of_queries) {
        // Each question against every article: questions x articles dot products, shared between the cores.
        let (query_ids, queries) = embed::load_queries(paths, source)?;
        let nearest_articles = in_parallel(&queries, |query| {
            let mut scored: Vec<(f64, usize)> = vectors.iter().enumerate().map(|(article, vector)| (dot(query, vector), article)).collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(ids[a.1].cmp(&ids[b.1])));
            scored.into_iter().take(k).map(|(_, article)| ids[article].clone()).collect::<Vec<String>>()
        });
        let rows: Vec<Value> = query_ids.iter().zip(nearest_articles).map(|(id, found)| json!({ "id": id, "neighbours": found })).collect();
        let path = paths.neighbours(&format!("{slug}.queries"));
        store::write_atomic(&path, &store::jsonl(&rows))?;
        return Ok(json!({ "source": source, "source_digest": digest, "k": k, "queries": rows.len(), "articles": ids.len(), "without_vector": missing.len(), "path": path.display().to_string(), "wall_s": started.elapsed().as_secs_f64() }));
    }
    if let Some(k) = options.neighbours {
        if ids.len() > MAX_ALL_PAIRS_ARTICLES {
            return Err(Fail::new(format!("every article against every other is {} x {} comparisons: above {MAX_ALL_PAIRS_ARTICLES} articles, ask for the neighbours of a set of questions (`--of-queries`)", ids.len(), ids.len())));
        }
        // Every pair once: n^2 dot products. Fine for the corpora this runs on, and said here
        // so that nobody points it at a million articles without noticing.
        let rows: Vec<Value> = (0..ids.len())
            .map(|i| {
                let mut others: Vec<(f64, &String)> = (0..ids.len()).filter(|j| *j != i).map(|j| (dot(&vectors[i], &vectors[j]), &ids[j])).collect();
                others.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(b.1)));
                json!({ "id": ids[i], "neighbours": others.iter().take(k).map(|(_, id)| *id).collect::<Vec<_>>() })
            })
            .collect();
        store::write_atomic(&paths.neighbours(&slug), &store::jsonl(&rows))?;
        return Ok(json!({ "source": source, "source_digest": digest, "k": k, "articles": ids.len(), "without_vector": missing.len(), "path": paths.neighbours(&slug).display().to_string(), "wall_s": started.elapsed().as_secs_f64() }));
    }

    let dims = vectors[0].len();
    let by_id: HashMap<&str, &Value> = articles.iter().map(|article| (text(article, "id"), article)).collect();

    if options.assign {
        let state: Value = serde_json::from_slice(&fs::read(paths.map_state()).map_err(|_| Fail::unavailable("no map to add to on this machine: run `newsearch map`"))?)?;
        let mut meta: Value = serde_json::from_slice(&fs::read(paths.map_meta())?)?;
        if text(&state, "source") != source || text(&state, "source_digest") != digest {
            return Err(Fail::unavailable(format!("the map on this machine was made from {} ({}), not {source} ({digest}): run `newsearch map`", text(&state, "source"), text(&state, "source_digest"))));
        }
        let clusters = state["clusters"].as_array().cloned().unwrap_or_default();
        let centres: Vec<Vec<f64>> = clusters.iter().map(|cluster| floats(&cluster["centre"])).collect();
        let transform = floats(&state["transform"]);
        let placed = store::read_by_id(&paths.map_points())?;
        let mut rows: Vec<Value> = Vec::new();
        let mut sizes = vec![0u64; centres.len()];
        let mut assigned = 0;
        for (id, vector) in ids.iter().zip(&vectors) {
            if let Some(row) = placed.get(id) {
                sizes[row["cluster"].as_u64().unwrap_or(0) as usize] += 1;
                rows.push(row.clone()); // an article already on the map does not move
                continue;
            }
            let (cluster, similarity) = nearest(&centres, vector);
            let found = &clusters[cluster];
            let axes = [floats(&found["axes"][0]), floats(&found["axes"][1])];
            let position = floats(&found["position"]);
            let [x, y] = place(vector, &floats(&found["middle"]), &axes, found["reach"].as_f64().unwrap_or(0.0), [position[0], position[1]], found["radius"].as_f64().unwrap_or(0.0));
            sizes[cluster] += 1;
            assigned += 1;
            let sub_centres: Vec<Vec<f64>> = found["sub_centres"].as_array().map(|centres| centres.iter().map(floats).collect()).unwrap_or_default();
            let sub = (!sub_centres.is_empty()).then(|| nearest(&sub_centres, vector).0);
            rows.push(json!({ "id": id, "cluster": cluster, "sub": sub, "x": round((x - transform[0]) * transform[2]), "y": round((y - transform[1]) * transform[2]), "similarity": round(similarity) }));
        }
        rows.sort_by(|a, b| text(a, "id").cmp(text(b, "id")));
        store::write_atomic(&paths.map_points(), &store::jsonl(&rows))?;
        for (cluster, size) in meta["clusters"].as_array_mut().into_iter().flatten().zip(&sizes) {
            cluster["size"] = json!(size);
        }
        let since = meta["assigned_since_made"].as_u64().unwrap_or(0) + assigned;
        meta["assigned_since_made"] = json!(since);
        meta["snapshot_id"] = json!(snapshot_id);
        meta["articles"] = json!(rows.len());
        meta["without_vector"] = json!(missing.len());
        store::write_atomic(&paths.map_meta(), (serde_json::to_string_pretty(&meta)? + "\n").as_bytes())?;
        return Ok(json!({ "source": source, "assigned": assigned, "assigned_since_made": since, "articles": rows.len(), "removed": placed.len().saturating_sub(rows.len() - assigned as usize), "without_vector": missing.len(), "wall_s": started.elapsed().as_secs_f64() }));
    }

    // Up to CLUSTERS topics as before; a corpus too large for that gets one per MEAN_TOPIC_SIZE articles, up to MAX_TOPICS.
    let k = MAX_TOPICS.min(CLUSTERS.min(vectors.len() / MIN_MEAN_CLUSTER_SIZE).max(vectors.len() / MEAN_TOPIC_SIZE)).max(1);
    let (raw_assignment, raw_centres, iterations, converged) = kmeans(&vectors, k, SEED);
    // Clusters are numbered by size, largest first, then by their first article: the numbering
    // does not depend on the order k-means happened to find them in.
    let mut order: Vec<usize> = (0..k).collect();
    let size_of = |cluster: usize| raw_assignment.iter().filter(|c| **c == cluster).count();
    let first_of = |cluster: usize| ids.iter().zip(&raw_assignment).find(|(_, c)| **c == cluster).map(|(id, _)| id.clone()).unwrap_or_default();
    order.sort_by(|a, b| size_of(*b).cmp(&size_of(*a)).then(first_of(*a).cmp(&first_of(*b))));
    let rank: HashMap<usize, usize> = order.iter().enumerate().map(|(new, old)| (*old, new)).collect();
    let assignment: Vec<usize> = raw_assignment.iter().map(|cluster| rank[cluster]).collect();
    let centres: Vec<Vec<f64>> = order.iter().map(|old| raw_centres[*old].clone()).collect();

    // Clusters: by the two directions in which their centres differ most, then moved apart.
    let mean: Vec<f64> = (0..dims).map(|d| centres.iter().map(|centre| centre[d]).sum::<f64>() / k as f64).collect();
    let centre_rows = centred(&centres.iter().collect::<Vec<_>>(), &mean);
    let global = principal_axes(&centre_rows, dims);
    let mut positions: Vec<[f64; 2]> = centre_rows.iter().map(|row| [dot(row, &global[0]), dot(row, &global[1])]).collect();
    let sizes: Vec<usize> = (0..k).map(|cluster| assignment.iter().filter(|c| **c == cluster).count()).collect();
    let radii: Vec<f64> = sizes.iter().map(|size| RADIUS * (*size as f64 / vectors.len() as f64).sqrt()).collect();
    let widest = positions.iter().flat_map(|p| p.iter()).fold(0.0f64, |best, x| best.max(x.abs()));
    if widest > 1e-12 {
        positions.iter_mut().for_each(|p| { p[0] *= START_HALF_WIDTH / widest; p[1] *= START_HALF_WIDTH / widest; });
    }
    let separated = separate(&mut positions, &radii);

    // Articles: inside their cluster's disc, by that cluster's own two directions.
    let mut state_clusters = Vec::new();
    let mut points: Vec<(usize, [f64; 2], f64)> = vec![(0, [0.0, 0.0], 0.0); vectors.len()];
    let mut sub_of: Vec<Option<usize>> = vec![None; vectors.len()];
    let mut members_of: Vec<Vec<usize>> = Vec::with_capacity(k);
    for cluster in 0..k {
        let members: Vec<usize> = (0..vectors.len()).filter(|i| assignment[*i] == cluster).collect();
        // A topic large enough is cut again, the same way, with a seed of its own.
        let wanted = MAX_SUBTOPICS.min(members.len() / SUBTOPIC_MEAN_SIZE);
        let mut sub_centres: Vec<Vec<f64>> = Vec::new();
        if wanted >= 2 {
            let member_vectors: Vec<Vec<f64>> = members.iter().map(|i| vectors[*i].clone()).collect();
            let (raw, raw_centres, _, _) = kmeans(&member_vectors, wanted, SEED + 1 + cluster as u64);
            let count = |sub: usize| raw.iter().filter(|s| **s == sub).count();
            let mut order: Vec<usize> = (0..wanted).collect();
            order.sort_by(|a, b| count(*b).cmp(&count(*a)).then(a.cmp(b)));
            let rank: HashMap<usize, usize> = order.iter().enumerate().map(|(new, old)| (*old, new)).collect();
            for (member, sub) in members.iter().zip(&raw) {
                sub_of[*member] = Some(rank[sub]);
            }
            sub_centres = order.iter().map(|old| raw_centres[*old].clone()).collect();
        }
        // Around the plain mean of the cluster's articles. The unit-length centre k-means compares
        // with is further out than any of them: measured from it, every article would differ in
        // the same direction and land on the same side of the disc.
        let middle: Vec<f64> = (0..dims).map(|d| members.iter().map(|i| vectors[*i][d]).sum::<f64>() / members.len() as f64).collect();
        let rows = centred(&members.iter().map(|i| &vectors[*i]).collect::<Vec<_>>(), &middle);
        let axes = principal_axes(&rows, dims);
        let reach = rows.iter().map(|row| (dot(row, &axes[0]).powi(2) + dot(row, &axes[1]).powi(2)).sqrt()).fold(0.0f64, f64::max);
        for member in &members {
            points[*member] = (cluster, place(&vectors[*member], &middle, &axes, reach, positions[cluster], radii[cluster]), dot(&centres[cluster], &vectors[*member]));
        }
        state_clusters.push(json!({ "centre": centres[cluster], "middle": middle, "axes": axes, "reach": reach, "position": positions[cluster], "radius": radii[cluster], "sub_centres": sub_centres }));
        members_of.push(members);
    }

    // One scale for both axes, so that a disc stays a disc: everything fits in the unit square.
    let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for cluster in 0..k {
        for axis in 0..2 {
            low[axis] = low[axis].min(positions[cluster][axis] - radii[cluster]);
            high[axis] = high[axis].max(positions[cluster][axis] + radii[cluster]);
        }
    }
    let scale = 1.0 / (high[0] - low[0]).max(high[1] - low[1]).max(1e-12);
    let to_unit = |p: [f64; 2]| [round((p[0] - low[0]) * scale), round((p[1] - low[1]) * scale)];

    let unit_position: Vec<[f64; 2]> = points.iter().map(|(_, position, _)| to_unit(*position)).collect();
    let mut rows: Vec<Value> = (0..ids.len()).map(|i| json!({ "id": ids[i], "cluster": points[i].0, "sub": sub_of[i], "x": unit_position[i][0], "y": unit_position[i][1], "similarity": round(points[i].2) })).collect();
    rows.sort_by(|a, b| text(a, "id").cmp(text(b, "id")));
    let titles: Vec<Vec<String>> = ids.iter().map(|id| title_words(by_id[id.as_str()])).collect();
    let words = specific_words(&titles, &assignment, k, DETAIL_WORDS);
    // What someone inspecting a topic needs: how tight it is, what names it, who writes it, which
    // articles are at its heart and which sit at its edge, what it is next to, and how it divides.
    let clusters: Vec<Value> = (0..k)
        .map(|cluster| {
            let members = &members_of[cluster];
            let [x, y] = to_unit(positions[cluster]);
            let mut by_similarity = members.clone();
            by_similarity.sort_by(|a, b| points[*b].2.total_cmp(&points[*a].2).then(ids[*a].cmp(&ids[*b])));
            let lowest = by_similarity.last().map_or(0.0, |i| points[*i].2);
            let mean_similarity = members.iter().map(|i| points[*i].2).sum::<f64>() / members.len().max(1) as f64;
            let mut sources: BTreeMap<&str, usize> = BTreeMap::new();
            for member in members {
                *sources.entry(text(by_id[ids[*member].as_str()], "source")).or_default() += 1;
            }
            let mut sources: Vec<(&str, usize)> = sources.into_iter().collect();
            sources.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            let mut near: Vec<(usize, f64)> = (0..k).filter(|other| *other != cluster).map(|other| (other, dot(&centres[cluster], &centres[other]))).collect();
            near.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let sub_count = members.iter().filter_map(|i| sub_of[*i]).max().map_or(0, |highest| highest + 1);
            let sub_titles: Vec<Vec<String>> = members.iter().map(|i| titles[*i].clone()).collect();
            let sub_assignment: Vec<usize> = members.iter().map(|i| sub_of[*i].unwrap_or(0)).collect();
            let sub_names = if sub_count > 0 { labels(&sub_titles, &sub_assignment, sub_count) } else { Vec::new() };
            let subtopics: Vec<Value> = (0..sub_count)
                .map(|sub| {
                    let inside: Vec<usize> = members.iter().copied().filter(|i| sub_of[*i] == Some(sub)).collect();
                    let mean = |axis: usize| round(inside.iter().map(|i| unit_position[*i][axis]).sum::<f64>() / inside.len().max(1) as f64);
                    json!({ "id": sub, "size": inside.len(), "label": sub_names[sub], "x": mean(0), "y": mean(1) })
                })
                .collect();
            json!({
                "id": cluster, "size": sizes[cluster], "label": words[cluster].iter().take(LABEL_WORDS).map(|(word, _)| word).collect::<Vec<_>>(),
                "x": x, "y": y, "r": round(radii[cluster] * scale),
                "cohesion": { "mean": round(mean_similarity), "lowest": round(lowest) },
                "words": words[cluster].iter().map(|(word, count)| json!([word, count])).collect::<Vec<_>>(),
                "sources": sources.iter().take(DETAIL_SOURCES).map(|(source, count)| json!([source, count])).collect::<Vec<_>>(), "sources_total": sources.len(),
                "central": by_similarity.iter().take(DETAIL_ARTICLES).map(|i| &ids[*i]).collect::<Vec<_>>(),
                "edge": by_similarity.iter().rev().take(DETAIL_ARTICLES.min(members.len().saturating_sub(DETAIL_ARTICLES))).map(|i| &ids[*i]).collect::<Vec<_>>(),
                "nearest": near.iter().take(NEAREST_TOPICS).map(|(other, similarity)| json!({ "id": other, "similarity": round(*similarity) })).collect::<Vec<_>>(),
                "subtopics": subtopics,
            })
        })
        .collect();
    let points_data = store::jsonl(&rows);
    let meta = json!({
        "snapshot_id": snapshot_id, "source": source, "source_digest": digest, "dims": dims,
        "articles": rows.len(), "without_vector": missing.len(), "assigned_since_made": 0,
        "clusters": clusters,
        "made_with": { "clusters_asked": CLUSTERS, "max_topics": MAX_TOPICS, "mean_topic_size": MEAN_TOPIC_SIZE, "max_subtopics": MAX_SUBTOPICS, "subtopic_mean_size": SUBTOPIC_MEAN_SIZE, "min_mean_cluster_size": MIN_MEAN_CLUSTER_SIZE, "seed": SEED, "kmeans_iterations": iterations, "kmeans_converged": converged, "discs_separated": separated },
        "layout": "A drawing, not a measurement. Topics are placed by the two main directions in which their centres differ, then packed until their discs touch nothing; a disc's area is proportional to its number of articles. Inside a disc, articles are placed by that topic's own two main directions. Neighbouring discs are close topics; distances are not to scale.",
        "map_id": store::content_id(&points_data),
    });
    store::write_atomic(&paths.map_points(), &points_data)?;
    store::write_atomic(&paths.map_meta(), (serde_json::to_string_pretty(&meta)? + "\n").as_bytes())?;
    let state = json!({ "source": source, "source_digest": digest, "transform": [low[0], low[1], scale], "clusters": state_clusters });
    store::write_atomic(&paths.map_state(), store::canonical(&state).as_bytes())?;

    let cluster_sizes: BTreeMap<String, usize> = sizes.iter().enumerate().map(|(cluster, size)| (cluster.to_string(), *size)).collect();
    Ok(json!({
        "source": source, "source_digest": digest, "map_id": meta["map_id"], "articles": rows.len(), "without_vector": missing.len(),
        "clusters": k, "cluster_sizes": cluster_sizes, "kmeans_iterations": iterations, "kmeans_converged": converged, "discs_separated": separated,
        "wall_s": started.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three tight groups of unit vectors in four dimensions.
    fn groups() -> Vec<Vec<f64>> {
        let mut vectors = Vec::new();
        for (group, axis) in [0usize, 1, 2].iter().enumerate() {
            for member in 0..6 {
                let mut vector = vec![0.02 * (member as f64 + 1.0), 0.03 * (group as f64 + 1.0), 0.01 * member as f64, 0.05];
                vector[*axis] += 1.0;
                unit(&mut vector);
                vectors.push(vector);
            }
        }
        vectors
    }

    #[test]
    fn kmeans_finds_the_groups_and_is_the_same_every_time() {
        let vectors = groups();
        let (assignment, centres, _, converged) = kmeans(&vectors, 3, SEED);
        assert!(converged && centres.len() == 3);
        for group in 0..3 {
            assert!(assignment[group * 6..group * 6 + 6].iter().all(|cluster| *cluster == assignment[group * 6]), "{assignment:?}");
        }
        assert_eq!(assignment.iter().collect::<HashSet<_>>().len(), 3);
        assert_eq!(kmeans(&vectors, 3, SEED).0, assignment);
        assert!(kmeans(&vectors, 18, SEED).1.len() == 18); // as many clusters as articles: every one gets its own
    }

    #[test]
    fn axes_are_orthogonal_unit_directions_with_a_fixed_sign() {
        let vectors = groups();
        let mean: Vec<f64> = (0..4).map(|d| vectors.iter().map(|v| v[d]).sum::<f64>() / vectors.len() as f64).collect();
        let rows = centred(&vectors.iter().collect::<Vec<_>>(), &mean);
        let [a, b] = principal_axes(&rows, 4);
        assert!((dot(&a, &a) - 1.0).abs() < 1e-9 && (dot(&b, &b) - 1.0).abs() < 1e-9 && dot(&a, &b).abs() < 1e-6);
        assert_eq!(principal_axes(&rows, 4), [a.clone(), b]);
        assert!(a.iter().cloned().fold(0.0f64, |best, x| if x.abs() > best.abs() { x } else { best }) > 0.0);
        // One row has no second direction: the axis stays empty instead of being noise.
        assert_eq!(principal_axes(&[vec![1.0, 0.0, 0.0, 0.0]], 4)[1], vec![0.0; 4]);
    }

    #[test]
    fn overlapping_discs_are_moved_apart_and_labels_name_what_is_specific() {
        let mut positions = vec![[0.0, 0.0], [0.0, 0.0], [0.05, 0.0], [3.0, 3.0]];
        let radii = vec![0.3, 0.2, 0.2, 0.1];
        assert!(separate(&mut positions, &radii));
        for i in 0..4 {
            for j in (i + 1)..4 {
                let distance = ((positions[i][0] - positions[j][0]).powi(2) + (positions[i][1] - positions[j][1]).powi(2)).sqrt();
                assert!(distance + 1e-9 >= radii[i] + radii[j] + DISC_GAP, "{i} {j} {distance}");
            }
        }
        assert!(positions[3][0] < 3.0 && positions[3][1] < 3.0); // a disc far from the others is drawn in: no empty quarter

        let titles: Vec<Vec<String>> = ["This election in Spain", "Spain votes in this election", "This Nvidia chip ruling", "Nvidia and this chip maker"].iter().map(|title| title_words(&json!({ "title": title }))).collect();
        let named = labels(&titles, &[0, 0, 1, 1], 2);
        // "this" is in both clusters and names neither; "in" and "the" are too short to name a topic.
        assert_eq!(named, vec![vec!["election".to_string(), "spain".to_string()], vec!["chip".to_string(), "nvidia".to_string()]]);
        assert_eq!(labels(&titles[..2], &[0, 0], 1)[0], vec!["election", "spain", "this"]); // one cluster: its most frequent words
    }

    #[test]
    fn an_article_is_placed_inside_its_disc() {
        let axes = [vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let centre = vec![0.0, 0.0, 1.0];
        assert_eq!(place(&[0.5, 0.0, 1.0], &centre, &axes, 0.5, [2.0, 2.0], 0.2), [2.2, 2.0]); // the one that differs most is on the rim
        assert_eq!(place(&[5.0, 0.0, 1.0], &centre, &axes, 0.5, [2.0, 2.0], 0.2), [2.2, 2.0]); // one that differs more is held there
        assert_eq!(place(&[0.0, 0.0, 1.0], &centre, &axes, 0.0, [2.0, 2.0], 0.2), [2.0, 2.0]); // a cluster of one: at the centre
    }
}
