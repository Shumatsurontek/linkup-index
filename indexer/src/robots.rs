//! robots.txt, after RFC 9309: read it, find the group that applies to this crawler, and say
//! which rule decides for a path.
//!
//! Three outcomes, kept apart because they mean different things to a reader of the corpus:
//! the file was read (its rules apply), there is no file (nothing is restricted), or the file
//! could not be read (nothing is requested, and that is not the publisher forbidding anything).
//! The outcome of each host is written to `data/snapshot/robots.jsonl`, one line per host.

use std::collections::BTreeMap;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::crawl::{self, ReadEnd};
use crate::store::{self, Fail, Paths, text};

/// What a robots.txt group must name to address this crawler (RFC 9309 §2.2.1: the product
/// token, not the whole User-Agent header).
pub const PRODUCT_TOKEN: &str = "newsearch";
/// RFC 9309 §2.5 asks for at least 500 KiB to be parsed. A longer file is read up to here and
/// recorded as truncated: its first rules still apply.
pub const MAX_ROBOTS_BYTES: usize = 512_000;
/// A declared Crawl-delay is honoured as written up to this. Above it the host is not requested
/// during the run, and the record says so: waiting less than asked would not be honouring it.
pub const MAX_CRAWL_DELAY: Duration = Duration::from_secs(60);

#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    pub allow: bool,
    pub pattern: String,
}

impl Rule {
    /// As written in the file: what a publisher can search for in their own robots.txt.
    pub fn label(&self) -> String {
        format!("{}: {}", if self.allow { "Allow" } else { "Disallow" }, self.pattern)
    }
}

/// The group that applies to this crawler, merged from every group naming it (or, failing that,
/// every `*` group).
#[derive(Debug, Default)]
pub struct Rules {
    /// `["newsearch"]`, `["*"]`, or empty when no group applies.
    pub group: Vec<String>,
    pub rules: Vec<Rule>,
    pub crawl_delay: Option<Duration>,
    pub truncated: bool,
}

pub enum Outcome {
    Rules(Rules),
    /// The host answered 4xx: there is no robots.txt, so nothing is restricted.
    NoFile,
    /// 5xx, 429 or no answer: the file exists or may exist and could not be read.
    Unreachable(String),
}

/// What the outcome means for one path.
#[derive(Debug, PartialEq)]
pub enum Verdict {
    Allowed,
    /// The rule that decided, as written.
    Disallowed(String),
    /// Not requested for a reason that is not a rule: the file is unreadable, or the host asks
    /// for a longer pause than this crawler takes.
    NotRequested(String),
}

/// The leading run of product-token characters of a `User-agent` value, lowercased: `Googlebot-News`,
/// `newsearch/0.3` -> `newsearch`. `*` stays `*`.
fn agent_token(value: &str) -> String {
    if value == "*" {
        return "*".to_string();
    }
    value.chars().take_while(|c| c.is_ascii_alphabetic() || *c == '_' || *c == '-').collect::<String>().to_ascii_lowercase()
}

pub fn parse(body: &str) -> Rules {
    struct Group {
        agents: Vec<String>,
        rules: Vec<Rule>,
        crawl_delay: Option<Duration>,
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut in_agents = false;
    for line in body.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((key, value)) = line.split_once(':') else { continue }; // blank lines never end a group
        let (key, value) = (key.trim().to_ascii_lowercase(), value.trim());
        match key.as_str() {
            "user-agent" => {
                if !in_agents {
                    groups.push(Group { agents: Vec::new(), rules: Vec::new(), crawl_delay: None });
                }
                groups.last_mut().expect("just pushed").agents.push(agent_token(value));
                in_agents = true;
            }
            "allow" | "disallow" => {
                in_agents = false;
                if let Some(group) = groups.last_mut() {
                    if !value.is_empty() {
                        group.rules.push(Rule { allow: key == "allow", pattern: value.to_string() });
                    }
                }
            }
            "crawl-delay" => {
                in_agents = false;
                if let (Some(group), Ok(seconds)) = (groups.last_mut(), value.parse::<f64>()) {
                    if seconds.is_finite() && seconds >= 0.0 {
                        group.crawl_delay = Some(Duration::from_secs_f64(seconds));
                    }
                }
            }
            // Sitemap, Host and anything else are not group members: they must not split a run
            // of User-agent lines, or the rules after them would apply to fewer crawlers.
            _ => {}
        }
    }
    let named = |token: &str| -> Vec<&Group> { groups.iter().filter(|group| group.agents.iter().any(|agent| agent == token)).collect() };
    let (label, chosen) = match named(PRODUCT_TOKEN) {
        own if !own.is_empty() => (PRODUCT_TOKEN, own),
        _ => ("*", named("*")),
    };
    if chosen.is_empty() {
        return Rules::default();
    }
    Rules {
        group: vec![label.to_string()],
        rules: chosen.iter().flat_map(|group| group.rules.iter().cloned()).collect(),
        // Several groups may each ask for a pause: the longest is the one that satisfies all.
        crawl_delay: chosen.iter().filter_map(|group| group.crawl_delay).max(),
        truncated: false,
    }
}

impl Rules {
    /// The longest matching pattern decides; on a tie, allow (RFC 9309 §2.2.2). None: no rule matches.
    pub fn decide(&self, path: &str) -> Option<&Rule> {
        let mut best: Option<&Rule> = None;
        for rule in &self.rules {
            if matches(rule.pattern.as_bytes(), path.as_bytes()) && best.is_none_or(|current| (rule.pattern.len(), rule.allow) > (current.pattern.len(), current.allow)) {
                best = Some(rule);
            }
        }
        best
    }
}

/// Prefix match with `*` (any run of characters) and a trailing `$` (end of path).
/// One pass with a single backtrack point, so a pattern full of `*` costs at most
/// pattern x path steps: a publisher's file cannot make the crawler spin.
pub fn matches(pattern: &[u8], path: &[u8]) -> bool {
    let (pattern, anchored) = match pattern.split_last() {
        Some((b'$', head)) => (head, true),
        _ => (pattern, false),
    };
    let (mut p, mut s) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;
    loop {
        if p == pattern.len() {
            if !anchored || s == path.len() {
                return true;
            }
        } else if pattern[p] == b'*' {
            star = Some((p, s));
            p += 1;
            continue;
        } else if s < path.len() && pattern[p] == path[s] {
            p += 1;
            s += 1;
            continue;
        }
        // Mismatch: let the last `*` take one more character, if any is left.
        match star {
            Some((star_p, star_s)) if star_s < path.len() => {
                star = Some((star_p, star_s + 1));
                p = star_p + 1;
                s = star_s + 1;
            }
            _ => return false,
        }
    }
}

impl Outcome {
    pub fn verdict(&self, path: &str) -> Verdict {
        match self {
            Outcome::NoFile => Verdict::Allowed,
            Outcome::Unreachable(reason) => Verdict::NotRequested(format!("robots.txt unreadable: {reason}")),
            Outcome::Rules(rules) => match rules.decide(path) {
                Some(rule) if !rule.allow => Verdict::Disallowed(rule.label()),
                _ => match rules.crawl_delay {
                    Some(delay) if delay > MAX_CRAWL_DELAY => {
                        Verdict::NotRequested(format!("Crawl-delay: {} s, above the {} s this crawler waits", delay.as_secs_f64(), MAX_CRAWL_DELAY.as_secs()))
                    }
                    _ => Verdict::Allowed,
                },
            },
        }
    }

    /// The pause to take between two requests to this host: the declared one when it is longer.
    pub fn delay(&self, default: Duration) -> Duration {
        match self {
            Outcome::Rules(Rules { crawl_delay: Some(declared), .. }) => default.max(*declared),
            _ => default,
        }
    }
}

/// Reads `origin/robots.txt` under the crawler's own limits: the same agent, the same total
/// deadline as a page, one retry on a timeout or a 5xx.
pub fn fetch(agent: &ureq::Agent, origin: &str, options: &crawl::Options) -> (Outcome, Option<u16>) {
    let mut last = (Outcome::Unreachable("no answer".to_string()), None);
    for _ in 0..crawl::ATTEMPTS {
        let deadline = Instant::now() + options.total_timeout;
        let response = match agent.get(&format!("{origin}/robots.txt")).call() {
            Ok(response) => response,
            Err(ureq::Error::Status(code, _)) => {
                if code == 429 || code >= 500 {
                    // The host is refusing or failing right now: its rules are unknown, not absent.
                    last = (Outcome::Unreachable(format!("HTTP {code}")), Some(code));
                    continue;
                }
                return (Outcome::NoFile, Some(code));
            }
            Err(ureq::Error::Transport(transport)) => {
                if crawl::is_timeout(&transport) {
                    last = (Outcome::Unreachable("timeout".to_string()), None);
                    continue;
                }
                return (Outcome::Unreachable(format!("{:?}", transport.kind())), None);
            }
        };
        let code = response.status();
        match crawl::read_capped(response.into_reader(), MAX_ROBOTS_BYTES, deadline) {
            (_, ReadEnd::TimedOut) => last = (Outcome::Unreachable("timeout".to_string()), None),
            (body, end) => {
                let mut rules = parse(&String::from_utf8_lossy(&body));
                rules.truncated = end == ReadEnd::TooLarge;
                return (Outcome::Rules(rules), Some(code));
            }
        }
    }
    last
}

/// One line of robots.jsonl: what the host's robots.txt answered, and every article of this
/// corpus it keeps the crawler from requesting, with the reason. No timestamp: the same answers
/// give the same bytes.
pub fn host_record(origin: &str, outcome: &Outcome, http_status: Option<u16>, articles: &[&Value]) -> Value {
    let mut not_requested = serde_json::Map::new();
    for article in articles {
        let path = crawl::split_url(text(article, "url")).map(|(_, path)| path).unwrap_or("/");
        match outcome.verdict(path) {
            Verdict::Allowed => {}
            Verdict::Disallowed(reason) | Verdict::NotRequested(reason) => {
                not_requested.insert(text(article, "id").to_string(), json!(reason));
            }
        }
    }
    let (kind, group, rules, crawl_delay_s, truncated, error) = match outcome {
        Outcome::Rules(rules) => ("rules", rules.group.clone(), rules.rules.len(), rules.crawl_delay.map(|delay| delay.as_secs_f64()), rules.truncated, None),
        Outcome::NoFile => ("no_file", Vec::new(), 0, None, false, None),
        Outcome::Unreachable(reason) => ("unreachable", Vec::new(), 0, None, false, Some(reason.clone())),
    };
    json!({
        "origin": origin, "outcome": kind, "http_status": http_status, "error": error,
        "product_token": PRODUCT_TOKEN, "group": group, "rules": rules, "crawl_delay_s": crawl_delay_s, "truncated": truncated,
        "articles": articles.len(), "not_requested": not_requested,
    })
}

/// Rewrites robots.jsonl: the given hosts replace their previous line, and a host with no
/// article left in the snapshot is dropped.
pub fn save_hosts(paths: &Paths, fresh: BTreeMap<String, Value>, current_origins: &[&String]) -> Result<(), Fail> {
    let mut hosts: BTreeMap<String, Value> = store::read_jsonl(&paths.robots())?.into_iter().map(|row| (text(&row, "origin").to_string(), row)).collect();
    hosts.extend(fresh);
    hosts.retain(|origin, _| current_origins.contains(&origin));
    let rows: Vec<Value> = hosts.into_values().collect();
    Ok(store::write_atomic(&paths.robots(), &store::jsonl(&rows))?)
}

/// `robots`: reads the robots.txt of every host of the snapshot and writes robots.jsonl.
/// One request per host; no page is requested and the crawl log is not opened.
pub fn run(paths: &Paths, options: &crawl::Options) -> Result<Value, Fail> {
    let started = Instant::now();
    let (_, articles) = store::load_articles(paths)?;
    let by_origin = crawl::by_origin(&articles);
    let hosts: Vec<(&String, &Vec<&Value>)> = by_origin.iter().collect();
    let mut fresh = BTreeMap::new();
    for batch in hosts.chunks(crawl::MAX_HOSTS_IN_PARALLEL) {
        let records: Vec<Value> = thread::scope(|scope| {
            let workers: Vec<_> = batch
                .iter()
                .map(|(origin, host_articles)| {
                    scope.spawn(move || {
                        let (outcome, http_status) = fetch(&crawl::agent(options), origin, options);
                        host_record(origin, &outcome, http_status, host_articles)
                    })
                })
                .collect();
            workers.into_iter().map(|worker| worker.join().expect("robots worker panicked")).collect()
        });
        for record in records {
            fresh.insert(text(&record, "origin").to_string(), record);
        }
    }
    let mut outcomes: BTreeMap<String, u64> = BTreeMap::new();
    let mut not_requested = 0;
    for record in fresh.values() {
        *outcomes.entry(text(record, "outcome").to_string()).or_default() += 1;
        not_requested += record["not_requested"].as_object().map_or(0, serde_json::Map::len);
    }
    let origins: Vec<&String> = by_origin.keys().collect();
    save_hosts(paths, fresh, &origins)?;
    Ok(json!({
        "hosts": origins.len(), "outcomes": outcomes, "articles_not_requested": not_requested,
        "user_agent": crawl::USER_AGENT, "product_token": PRODUCT_TOKEN, "wall_s": started.elapsed().as_secs_f64(),
    }))
}

/// `robots --url U`: the verdict for one URL, read live. Nothing is written.
pub fn check(url: &str, options: &crawl::Options) -> Result<Value, Fail> {
    let (origin, path) = crawl::split_url(url).ok_or_else(|| Fail::new(format!("not an absolute URL: {url:?}")))?;
    let (outcome, http_status) = fetch(&crawl::agent(options), origin, options);
    let (allowed, reason) = match outcome.verdict(path) {
        Verdict::Allowed => (true, None),
        Verdict::Disallowed(reason) | Verdict::NotRequested(reason) => (false, Some(reason)),
    };
    let mut record = host_record(origin, &outcome, http_status, &[]);
    let fields = record.as_object_mut().expect("host_record returns an object");
    fields.remove("articles");
    fields.remove("not_requested");
    fields.insert("url".to_string(), json!(url));
    fields.insert("path".to_string(), json!(path));
    fields.insert("allowed".to_string(), json!(allowed));
    fields.insert("reason".to_string(), json!(reason));
    fields.insert("user_agent".to_string(), json!(crawl::USER_AGENT));
    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks(rules: &Rules, path: &str) -> bool {
        rules.decide(path).is_some_and(|rule| !rule.allow)
    }

    #[test]
    fn longest_match_decides_and_our_group_wins() {
        let rules = parse("User-agent: *\nDisallow: /private\nAllow: /private/press\nDisallow: /*.pdf$\n\nUser-agent: othercrawler\nDisallow: /\n");
        assert!(!blocks(&rules, "/news/a") && blocks(&rules, "/private/x") && !blocks(&rules, "/private/press/1"));
        assert!(blocks(&rules, "/files/report.pdf") && !blocks(&rules, "/files/report.pdf?page=2"));
        assert_eq!(rules.decide("/private/x").map(Rule::label), Some("Disallow: /private".to_string()));
        let named = parse("User-agent: *\nAllow: /\n\nUser-agent: Newsearch\nDisallow: /live\n");
        assert!(blocks(&named, "/live/blog") && !blocks(&named, "/news") && named.group == ["newsearch"]);
        assert!(!blocks(&parse(""), "/anything") && !blocks(&parse("User-agent: *\nDisallow:\n"), "/x"));
    }

    #[test]
    fn a_group_is_ours_only_when_it_names_our_product_token() {
        // `news`, `NewsNow` and an empty value all start like our name and are someone else's group.
        for other in ["news", "NewsNow", "news-please", "", "newsearcher"] {
            let rules = parse(&format!("User-agent: {other}\nDisallow: /\n\nUser-agent: *\nDisallow: /private\n"));
            assert!(!blocks(&rules, "/news") && blocks(&rules, "/private") && rules.group == ["*"], "{other:?}");
        }
        // The token is matched without its version, in any case.
        assert!(blocks(&parse("User-agent: NewSearch/0.3\nDisallow: /\n"), "/news"));
    }

    #[test]
    fn groups_naming_the_same_agent_are_merged_and_other_lines_do_not_split_a_group() {
        let merged = parse("User-agent: *\nDisallow: /a\n\nUser-agent: bingbot\nDisallow: /\n\nUser-agent: *\nDisallow: /b\nCrawl-delay: 4\n");
        assert!(blocks(&merged, "/a/1") && blocks(&merged, "/b/1") && !blocks(&merged, "/c"));
        assert_eq!(merged.crawl_delay, Some(Duration::from_secs(4)));
        // A Sitemap line or a blank line between two User-agent lines leaves them in one group.
        let split = parse("User-agent: bingbot\nSitemap: https://a.example/map.xml\n\nUser-agent: *\nDisallow: /private\n");
        assert!(blocks(&split, "/private/x"));
        let blank = parse("User-agent: *\n\nDisallow: /private\n\nDisallow: /tmp\n");
        assert!(blocks(&blank, "/private/x") && blocks(&blank, "/tmp/x"));
    }

    #[test]
    fn a_pattern_full_of_wildcards_is_answered_at_once() {
        let pattern = format!("/{}b", "*a".repeat(40));
        let path = format!("/{}", "a".repeat(4000));
        let started = Instant::now();
        assert!(!matches(pattern.as_bytes(), path.as_bytes()));
        assert!(started.elapsed() < Duration::from_secs(1), "{:?}", started.elapsed());
        assert!(matches(b"/*/partials*", b"/x/partials/1") && matches(b"/a$", b"/a") && !matches(b"/a$", b"/ab") && matches(b"/a", b"/ab"));
        assert!(matches(b"/*.pdf$", b"/x.pdf.pdf") && matches(b"", b"/") && matches(b"/a$b", b"/a$bc"));
    }

    #[test]
    fn an_unreadable_file_is_not_a_disallow_and_a_long_delay_is_said_as_one() {
        assert_eq!(Outcome::NoFile.verdict("/x"), Verdict::Allowed);
        assert_eq!(Outcome::Unreachable("timeout".into()).verdict("/x"), Verdict::NotRequested("robots.txt unreadable: timeout".into()));
        let slow = Outcome::Rules(parse("User-agent: *\nCrawl-delay: 120\nDisallow: /private\n"));
        assert!(matches!(slow.verdict("/news"), Verdict::NotRequested(reason) if reason.starts_with("Crawl-delay: 120 s")));
        assert_eq!(slow.verdict("/private/x"), Verdict::Disallowed("Disallow: /private".into()));
        let polite = Outcome::Rules(parse("User-agent: *\nCrawl-delay: 2\n"));
        assert_eq!(polite.verdict("/news"), Verdict::Allowed);
        assert_eq!(polite.delay(Duration::from_millis(300)), Duration::from_secs(2));
        assert_eq!(Outcome::NoFile.delay(Duration::from_millis(300)), Duration::from_millis(300));
    }
}
