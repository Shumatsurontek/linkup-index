//! Stage 3: raw HTML -> the article's prose, as ordered paragraphs under their headings.
//!
//! A cascade of deterministic extractors, after dompruner (github.com/dong7812/dompruner-py):
//! 1. semantic: walk <article> / <main>, dropping navigation, ads, forms and share widgets;
//! 2. density:  if that finds too little, take the container with the most text per tag and
//!              the fewest links, and walk it;
//! 3. document: last resort, walk the whole page.
//! No model is involved. The output lives in a local gitignored cache; only its size and hash
//! are committed (data/snapshot/crawl.jsonl).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Read;
use std::thread;
use std::time::Instant;

use flate2::read::GzDecoder;
use scraper::{ElementRef, Html, Node};
use serde_json::{Value, json};

use crate::store::{self, Fail, Paths, text};

const NOISE_TAGS: [&str; 16] = [
    "script", "style", "nav", "footer", "header", "aside", "noscript", "iframe", "form", "button", "svg", "figure", "figcaption", "template", "dialog", "select",
];
const NOISE_ROLES: [&str; 8] = ["navigation", "menu", "menubar", "banner", "complementary", "search", "dialog", "contentinfo"];
const NOISE_WORDS: [&str; 25] = [
    "nav", "menu", "breadcrumb", "cookie", "consent", "advert", "promo", "popup", "modal", "share", "social", "newsletter", "subscribe", "signup", "related",
    "recommend", "trending", "comment", "sidebar", "footer", "byline", "caption", "toolbar", "paywall", "teaser",
];
const HEADINGS: [&str; 4] = ["h1", "h2", "h3", "h4"];
const PARAGRAPHS: [&str; 3] = ["p", "li", "blockquote"];
/// Text inside these never reads as prose, even when it sits inside a paragraph.
const NOT_TEXT: [&str; 3] = ["script", "style", "template"];

const MIN_PARAGRAPH_CHARS: usize = 40;
const MAX_LINK_RATIO: f64 = 0.5; // a paragraph that is mostly link text is navigation
const MIN_COVERAGE_BLOCKS: usize = 3;
const MIN_COVERAGE_CHARS: usize = 400;
const MIN_CONTAINER_CHARS: usize = 200;
const MAX_BLOCKS: usize = 400; // a body cut here is flagged `truncated`, never cut silently
const MAX_SEMANTIC_CANDIDATES: usize = 12;

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub heading: String,
    pub text: String,
}

pub struct Extraction {
    pub layer: &'static str, // "semantic" | "density" | "document" | "none"
    pub blocks: Vec<Block>,
    pub truncated: bool,
}

/// True if the *block* part of a class or id names a noise component. `sidebar__item` and
/// `PromoLink` are noise; `content__beside-sidebar` is content laid out next to a sidebar:
/// in BEM the part after `__` or `--` describes position, not what the element is.
fn names_noise(name: &str) -> bool {
    let block = name.split("__").next().unwrap_or("").split("--").next().unwrap_or("").to_lowercase();
    block.split(['-', '_']).any(|word| !word.is_empty() && NOISE_WORDS.iter().any(|noise| word.starts_with(noise)))
}

fn is_noise(element: &ElementRef) -> bool {
    let value = element.value();
    NOISE_TAGS.contains(&value.name())
        || value.attr("role").is_some_and(|role| NOISE_ROLES.contains(&role))
        || value.attr("aria-hidden") == Some("true")
        || value.classes().any(names_noise)
        || value.id().is_some_and(names_noise)
}

/// The element's text: every text node, trimmed, joined by one space, whitespace collapsed.
fn clean(element: &ElementRef) -> String {
    let mut parts: Vec<&str> = Vec::new();
    collect_text(element, &mut parts);
    parts.join(" ").split_whitespace().collect::<Vec<_>>().join(" ")
}

fn collect_text<'a>(element: &ElementRef<'a>, parts: &mut Vec<&'a str>) {
    for child in element.children() {
        match child.value() {
            Node::Text(node) => {
                let trimmed = node.trim();
                if !trimmed.is_empty() {
                    parts.push(trimmed);
                }
            }
            Node::Element(inner) if !NOT_TEXT.contains(&inner.name()) => {
                collect_text(&ElementRef::wrap(child).expect("an element node"), parts);
            }
            _ => {}
        }
    }
}

fn descendants<'a>(element: &ElementRef<'a>) -> impl Iterator<Item = ElementRef<'a>> {
    element.descendants().skip(1).filter_map(ElementRef::wrap)
}

fn link_chars(element: &ElementRef) -> usize {
    descendants(element).filter(|node| node.value().name() == "a").map(|link| clean(&link).chars().count()).sum()
}

/// Depth-first walk in document order. Stops at block tags, skips noise subtrees.
fn collect(root: &ElementRef) -> Vec<Block> {
    fn walk(node: &ElementRef, blocks: &mut Vec<Block>, seen: &mut HashSet<String>, heading: &mut String) {
        for child in node.children().filter_map(ElementRef::wrap) {
            if is_noise(&child) {
                continue;
            }
            let name = child.value().name();
            if HEADINGS.contains(&name) {
                let title = clean(&child);
                if (3..=200).contains(&title.chars().count()) {
                    *heading = title;
                }
                continue;
            }
            if !PARAGRAPHS.contains(&name) {
                walk(&child, blocks, seen, heading);
                continue;
            }
            let paragraph = clean(&child);
            let length = paragraph.chars().count();
            if length < MIN_PARAGRAPH_CHARS || seen.contains(&paragraph) {
                continue;
            }
            if link_chars(&child) as f64 / length as f64 > MAX_LINK_RATIO {
                continue;
            }
            seen.insert(paragraph.clone());
            blocks.push(Block { heading: heading.clone(), text: paragraph });
        }
    }
    let mut blocks = Vec::new();
    walk(root, &mut blocks, &mut HashSet::new(), &mut String::new());
    blocks
}

fn total_chars(blocks: &[Block]) -> usize {
    blocks.iter().map(|block| block.text.chars().count()).sum()
}

fn covers(blocks: &[Block]) -> bool {
    blocks.len() >= MIN_COVERAGE_BLOCKS && total_chars(blocks) >= MIN_COVERAGE_CHARS
}

/// Text per tag, discounted by link share and by depth: the block that reads like prose.
fn densest_container<'a>(document: &'a Html) -> Option<ElementRef<'a>> {
    let mut best: Option<(f64, ElementRef<'a>)> = None;
    for node in descendants(&document.root_element()).filter(|node| ["article", "main", "section", "div"].contains(&node.value().name())) {
        if is_noise(&node) || node.ancestors().filter_map(ElementRef::wrap).any(|parent| is_noise(&parent)) {
            continue;
        }
        let text_chars = clean(&node).chars().count();
        if text_chars < MIN_CONTAINER_CHARS {
            continue;
        }
        // Direct paragraphs count twice: prefer the block that holds the prose over its ancestors.
        let direct = node.children().filter_map(ElementRef::wrap).filter(|child| child.value().name() == "p").count();
        let paragraphs = direct + descendants(&node).filter(|inner| inner.value().name() == "p").count();
        if paragraphs == 0 {
            continue;
        }
        let tags = descendants(&node).count().max(1);
        let depth = node.ancestors().count();
        let score = (text_chars as f64 / tags as f64) * (1.0 - link_chars(&node) as f64 / text_chars as f64) * (1.0 - 0.03 * depth as f64).max(0.0) * paragraphs.min(20) as f64;
        if best.as_ref().is_none_or(|(top, _)| score > *top) {
            best = Some((score, node));
        }
    }
    best.map(|(_, node)| node)
}

pub fn extract(html: &str) -> Extraction {
    let document = Html::parse_document(html);
    let root = document.root_element();
    let mut candidates: Vec<(&'static str, Vec<Block>)> = Vec::new();

    // A page often has several <article> elements (teaser cards): keep the one with most prose.
    let named = |name: &'static str| descendants(&root).filter(move |node| node.value().name() == name);
    let semantic: Vec<ElementRef> = named("article").chain(named("main")).chain(descendants(&root).filter(|node| node.value().attr("role") == Some("main"))).take(MAX_SEMANTIC_CANDIDATES).collect();
    let mut richest: Option<Vec<Block>> = None;
    for node in &semantic {
        let blocks = collect(node);
        if richest.as_ref().is_none_or(|best| total_chars(&blocks) > total_chars(best)) {
            richest = Some(blocks);
        }
    }
    if let Some(blocks) = richest {
        candidates.push(("semantic", blocks));
    }
    if candidates.last().is_none_or(|(_, blocks)| !covers(blocks)) {
        if let Some(dense) = densest_container(&document) {
            candidates.push(("density", collect(&dense)));
        }
    }
    if candidates.last().is_none_or(|(_, blocks)| !covers(blocks)) {
        let body = named("body").next().unwrap_or(root);
        candidates.push(("document", collect(&body)));
    }

    for (layer, mut blocks) in candidates {
        if covers(&blocks) {
            let truncated = blocks.len() > MAX_BLOCKS;
            blocks.truncate(MAX_BLOCKS);
            return Extraction { layer, blocks, truncated };
        }
    }
    Extraction { layer: "none", blocks: Vec::new(), truncated: false }
}

fn gunzip(path: &std::path::Path) -> Result<Vec<u8>, Fail> {
    let mut html = Vec::new();
    GzDecoder::new(fs::File::open(path)?).read_to_end(&mut html)?;
    Ok(html)
}

/// One article: its crawl.jsonl row, and how many raw and kept characters it contributed.
fn prune_one(paths: &Paths, article: &Value, log: &BTreeMap<String, Value>) -> Result<(Value, usize, usize), Fail> {
    let id = text(article, "id");
    let not_crawled = json!({ "status": "not_crawled", "http_status": null, "bytes": 0 });
    let fetched = log.get(id).unwrap_or(&not_crawled);
    let mut row = json!({
        "id": id, "status": text(fetched, "status"), "http_status": fetched["http_status"], "bytes": fetched["bytes"],
        "layer": null, "words": 0, "truncated": false, "body_sha": null,
    });
    if text(fetched, "status") != "ok" {
        return Ok((row, 0, 0));
    }
    let page = paths.page(id);
    if !page.exists() {
        row["status"] = json!("not_cached"); // fetched on another machine; the page is not in this cache
        return Ok((row, 0, 0));
    }
    let html = gunzip(&page)?;
    let extraction = extract(&String::from_utf8_lossy(&html));
    if extraction.blocks.is_empty() {
        row["status"] = json!("no_content"); // fetched, but nothing that reads like an article
        let _ = fs::remove_file(paths.body(id));
        return Ok((row, 0, 0));
    }
    let blocks: Vec<Value> = extraction.blocks.iter().map(|block| json!({ "heading": block.heading, "text": block.text })).collect();
    let file = store::canonical(&json!({ "id": id, "blocks": blocks })).into_bytes();
    store::write_atomic(&paths.body(id), &file)?;
    let prose = store::prose(&blocks);
    row["layer"] = json!(extraction.layer);
    row["words"] = json!(prose.split_whitespace().count());
    row["truncated"] = json!(extraction.truncated);
    row["body_sha"] = json!(store::body_sha(&file));
    Ok((row, html.len(), prose.chars().count()))
}

/// Prunes every fetched page and writes data/snapshot/crawl.jsonl: one line per article with
/// what the crawl answered and what the extraction kept. That file, not the bodies, is what
/// the repository commits and what pins the prose arm's index.
pub fn run(paths: &Paths) -> Result<Value, Fail> {
    let started = Instant::now();
    let (_, articles) = store::load_articles(paths)?;
    let log: BTreeMap<String, Value> = match fs::read(paths.fetch_log()) {
        Ok(data) => serde_json::from_slice(&data)?,
        Err(_) => BTreeMap::new(),
    };
    fs::create_dir_all(paths.bodies())?;

    // Pages are independent: one worker per core, results kept in article order.
    let workers = thread::available_parallelism().map(usize::from).unwrap_or(1);
    let chunk = articles.len().div_ceil(workers).max(1);
    let results: Vec<(Value, usize, usize)> = thread::scope(|scope| -> Result<_, Fail> {
        let handles: Vec<_> = articles.chunks(chunk).map(|part| scope.spawn(|| part.iter().map(|article| prune_one(paths, article, &log)).collect::<Result<Vec<_>, Fail>>())).collect();
        let mut all = Vec::with_capacity(articles.len());
        for handle in handles {
            all.extend(handle.join().expect("prune worker panicked")?);
        }
        Ok(all)
    })?;

    let rows: Vec<Value> = results.iter().map(|(row, _, _)| row.clone()).collect();
    let data = store::jsonl(&rows);
    store::write_atomic(&paths.crawl(), &data)?;

    let with_body: Vec<&Value> = rows.iter().filter(|row| !row["body_sha"].is_null()).collect();
    let mut statuses: BTreeMap<&str, u64> = BTreeMap::new();
    let mut layers: BTreeMap<&str, u64> = BTreeMap::new();
    for row in &rows {
        *statuses.entry(text(row, "status")).or_default() += 1;
    }
    for row in &with_body {
        *layers.entry(text(row, "layer")).or_default() += 1;
    }
    let mut words: Vec<u64> = with_body.iter().map(|row| row["words"].as_u64().unwrap_or(0)).collect();
    words.sort_unstable();
    let raw: usize = results.iter().map(|(_, raw, _)| raw).sum();
    let kept: usize = results.iter().map(|(_, _, kept)| kept).sum();
    Ok(json!({
        "crawl_id": store::content_id(&data),
        "articles": rows.len(),
        "with_body": with_body.len(),
        "statuses": statuses,
        "layers": layers,
        "truncated": rows.iter().filter(|row| row["truncated"] == json!(true)).count(),
        "words_total": words.iter().sum::<u64>(),
        "words_median": words.get(words.len() / 2).copied().unwrap_or(0),
        "raw_html_chars": raw,
        "kept_chars": kept,
        "reduction": if raw > 0 { json!(1.0 - kept as f64 / raw as f64) } else { Value::Null },
        "workers": workers,
        "wall_s": started.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: &str = r#"<html><head><script>var x = "A sentence inside a script that must never be indexed at all.";</script></head><body>
<nav><p>Home, world, business and all the other sections of the site are listed here.</p></nav>
<div class="cookie-banner"><p>We use cookies to improve your experience on this website, accept all.</p></div>
<main><div class="t-content__beside-sidebar">
  <h1>Port strike enters second week</h1>
  <p>Dock workers at the country's largest port voted on Monday to extend their strike. More than four thousand people took part in the ballot, the highest turnout in a decade.</p>
  <div class="related-links"><p>Read more: ten other stories about strikes that you might like.</p></div>
  <h2>What the union wants</h2>
  <p>The union is asking for a nine percent rise and limits on automated cranes. Managers have offered five percent over two years and a review of the equipment plan.</p>
  <p class="share-tools">Share this article on your favourite social network right now.</p>
  <p>Shipping lines have started to divert vessels to smaller harbours along the coast. Exporters of fruit and car parts say the delays are already costing them contracts.</p>
  <p><a href="/a">A paragraph that is nothing but one long link to another page entirely.</a></p>
  <figure><figcaption>A caption describing the photograph of the cranes at the port.</figcaption></figure>
</div></main>
<footer><p>Copyright notice and a long list of legal links for the publisher's website.</p></footer></body></html>"#;

    #[test]
    fn keeps_the_prose_and_drops_the_page_furniture() {
        let extraction = extract(PAGE);
        assert_eq!(extraction.layer, "semantic");
        let seen: Vec<(&str, &str)> = extraction.blocks.iter().map(|block| (block.heading.as_str(), &block.text[..22])).collect();
        assert_eq!(seen, vec![("Port strike enters second week", "Dock workers at the co"), ("What the union wants", "The union is asking fo"), ("What the union wants", "Shipping lines have st")]);
        let all = extraction.blocks.iter().map(|block| block.text.as_str()).collect::<Vec<_>>().join("\n");
        for noise in ["cookies", "Read more", "Share this", "Copyright", "script", "caption", "long link", "sections of the site"] {
            assert!(!all.contains(noise), "{noise}");
        }
    }

    #[test]
    fn falls_back_to_the_densest_block_and_admits_when_there_is_nothing() {
        let paragraphs: String = (0..6).map(|i| format!("<p>Paragraph {i} of a story published without any semantic container around it.</p>")).collect();
        assert_eq!(extract(&format!("<html><body><div id='x'><div>{paragraphs}</div></div><div><a href='/'>home</a></div></body></html>")).layer, "density");
        assert_eq!(extract("<html><body><div id='app'></div><script>render()</script></body></html>").layer, "none");
        assert!(names_noise("sidebar__item") && names_noise("PromoLink") && !names_noise("t-content__beside-sidebar"));
    }
}
