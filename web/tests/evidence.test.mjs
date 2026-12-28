import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { extractSiteKey, findQuoteSpan, locateQuotes, tokenizeWithSpans, overallEvidence, evidenceFromSummary } from "../src/lib/evidence.ts";
import { loadCurrentReport, StreamGeneration } from "../src/lib/run-state.ts";
import { subscribeResearchStream } from "../src/lib/api.ts";

const sharedNumericFixtures = JSON.parse(
  readFileSync(new URL("../../tests/fixtures/numeric_receipt_fixtures.json", import.meta.url), "utf8")
);

test("quote highlights the actual complete occurrence, never the prefix of a number", () => {
  const source = "The rate was 500. Later the rate was 50.";
  const span = findQuoteSpan(source, "the rate was 50");
  assert.deepEqual(span, [source.lastIndexOf("the rate was 50"), source.length - 1]);
  const highlights = locateQuotes(source, [{ claim_id: "c", quote_verified: true, verbatim_quote: "the rate was 50" }]);
  assert.equal(highlights[0].start, source.lastIndexOf("the rate was 50"));
});

test("receipt tokens retain numerical punctuation and signs", () => {
  for (const value of ["50.1", "50,000", "50 000", "-50", "+50", "−50", "50%", "50 %", "50‰"]) {
    const source = "The rate was " + value + ".";
    assert.equal(findQuoteSpan(source, "the rate was 50"), null, value);
    const span = findQuoteSpan(source, "the rate was " + value);
    assert.equal(source.slice(...span), source.slice(0, -1));
  }
  assert.equal(findQuoteSpan("The rate was 50.", "the rate was -50"), null);
  assert.equal(findQuoteSpan("The rate was 50.2.", "the rate was 50.1"), null);
});

test("ordinary prose punctuation remains normalized with correct offsets", () => {
  const source = "İstanbul: the “state-of-the-art” system worked.";
  const span = findQuoteSpan(source, "the state of the art system worked");
  assert.equal(source.slice(...span), "the “state-of-the-art” system worked");
});

test("shared numeric receipt fixtures match backend tokenization and highlight spans", () => {
  for (const tc of sharedNumericFixtures.tokenization_cases) {
    const tokens = tokenizeWithSpans(tc.text).map((t) => t.word);
    assert.deepEqual(tokens, tc.expected_tokens, tc.name);
  }
  for (const rc of sharedNumericFixtures.receipt_cases) {
    const span = findQuoteSpan(rc.source, rc.quote);
    if (rc.expected_match) {
      assert.ok(span !== null, `expected match for [${rc.category}] ${rc.quote} in ${rc.source}`);
      assert.equal(rc.source.slice(...span), rc.expected_slice, `${rc.category}: ${rc.quote}`);
      const highlights = locateQuotes(rc.source, [
        { claim_id: "C1", quote_verified: true, verbatim_quote: rc.quote },
      ]);
      assert.equal(highlights.length, 1);
      assert.equal(rc.source.slice(highlights[0].start, highlights[0].end), rc.expected_slice);
    } else {
      assert.equal(span, null, `expected rejection for [${rc.category}] ${rc.quote} in ${rc.source}`);
    }
  }
});

function report(verified, domains, edges = true) {
  return {
    overall_consensus: .95,
    sources: domains.map((domain, i) => ({ source_id: "S" + i, domain, authority_tier: "official_primary" })),
    evidence_graph: {
      claims: verified.map((quote_verified, i) => ({ claim_id: "C" + i, source_id: "S" + i, quote_verified })),
      conflicts: [],
      edges: edges ? [{ relation: "supports", source_claim_id: "C0", target_claim_id: "C1" }] : []
    }
  };
}

test("strong evidence requires verified cross-domain support", () => {
  assert.equal(overallEvidence(report([false, false], ["a", "b"])).level, "moderate");
  assert.equal(overallEvidence(report([true, false], ["a", "b"])).level, "moderate");
  assert.equal(overallEvidence(report([true, true], ["a", "a"])).level, "moderate");
  assert.equal(overallEvidence(report([true, true], ["a", "b"], false)).level, "moderate");
  assert.equal(overallEvidence(report([true, true], ["a", "b"])).level, "strong");
  assert.notEqual(evidenceFromSummary(.95, 2).label, "Strong evidence");
});

test("extractSiteKey and overallEvidence do not treat subdomains or port variants as independent sites", () => {
  assert.equal(extractSiteKey("docs.python.org:443"), "python.org");
  assert.equal(extractSiteKey("DOCS.PYTHON.ORG"), "python.org");
  assert.equal(extractSiteKey("blog.example.com"), "example.com");
  assert.equal(extractSiteKey("docs.example.com"), "example.com");
  assert.equal(extractSiteKey("news.bbc.co.uk"), "bbc.co.uk");
  assert.equal(extractSiteKey("www.bbc.co.uk"), "bbc.co.uk");
  assert.equal(extractSiteKey("oxford.ac.uk"), "oxford.ac.uk");
  assert.equal(extractSiteKey("cambridge.ac.uk"), "cambridge.ac.uk");
  assert.equal(extractSiteKey("unknown"), "");
  assert.equal(extractSiteKey("docs.python.org:99999"), "");

  // Distinct subdomains, case variants, or explicit ports of one site cannot trigger "Strong evidence"
  const subdomainEv = overallEvidence(report([true, true], ["blog.example.com", "docs.example.com"]));
  assert.equal(subdomainEv.level, "moderate");
  assert.match(subdomainEv.reason, /1 independent site/);

  const portEv = overallEvidence(report([true, true], ["docs.python.org:443", "DOCS.PYTHON.ORG"]));
  assert.equal(portEv.level, "moderate");
  assert.match(portEv.reason, /1 independent site/);

  const bbcEv = overallEvidence(report([true, true], ["news.bbc.co.uk", "www.bbc.co.uk"]));
  assert.equal(bbcEv.level, "moderate");
  assert.match(bbcEv.reason, /1 independent site/);

  // Distinct organizations under multi-part public suffixes remain independent
  const multiOrgEv = overallEvidence(report([true, true], ["oxford.ac.uk", "cambridge.ac.uk"]));
  assert.equal(multiOrgEv.level, "strong");
  assert.match(multiOrgEv.reason, /2 independent sites/);

  // Parity checks for com.ph, IPv6 (bracketed/bare/expanded), and UTS #46 IDN hostnames
  assert.equal(extractSiteKey("https://news.inquirer.com.ph/article"), "inquirer.com.ph");
  assert.equal(extractSiteKey("https://www.inquirer.com.ph/article"), "inquirer.com.ph");
  assert.notEqual(extractSiteKey("site-a.com.ph"), extractSiteKey("site-b.com.ph"));
  assert.equal(overallEvidence(report([true, true], ["news.inquirer.com.ph", "www.inquirer.com.ph"])).level, "moderate");

  assert.equal(extractSiteKey("http://[2001:0db8:0000:0000::1]:443/path"), "2001:db8::1");
  assert.equal(extractSiteKey("2001:0db8:0000:0000::1"), "2001:db8::1");
  assert.equal(extractSiteKey("2001:db8::1"), "2001:db8::1");
  assert.equal(overallEvidence(report([true, true], ["2001:0db8:0000:0000::1", "2001:db8::1"])).level, "moderate");

  assert.equal(extractSiteKey("https://straße.de/a"), "xn--strae-oqa.de");
  assert.equal(extractSiteKey("https://sub.straße.de/b"), "xn--strae-oqa.de");
  assert.equal(extractSiteKey("https://xn--strae-oqa.de/c"), "xn--strae-oqa.de");
  assert.equal(extractSiteKey("https://münchen.de./a"), "xn--mnchen-3ya.de");
  assert.equal(extractSiteKey("https://münchen.de。/b"), "xn--mnchen-3ya.de");
  assert.equal(extractSiteKey("https://sub.bücher.com.ph/a"), "xn--bcher-kva.com.ph");
  assert.equal(extractSiteKey("https://www.bücher.com.ph/b"), "xn--bcher-kva.com.ph");
  assert.equal(overallEvidence(report([true, true], ["straße.de", "sub.straße.de"])).level, "moderate");
});

test("a delayed report cannot overwrite a newer route", async () => {
  let route = "A";
  let displayed;
  let resolveA;
  const fetcher = (id) => id === "A"
    ? new Promise(resolve => { resolveA = resolve; })
    : Promise.resolve({ run_id: "B" });
  const requestA = loadCurrentReport("A", fetcher, () => route === "A", v => { displayed = v; });
  route = "B";
  await loadCurrentReport("B", fetcher, () => route === "B", v => { displayed = v; });
  resolveA({ run_id: "A" });
  await requestA;
  assert.equal(displayed.run_id, "B");
  await assert.rejects(loadCurrentReport("B", async () => ({ run_id: "A" }), () => true, () => {}), /different report/);
});

test("stale stream callbacks cannot regain ownership after another stream or unmount", () => {
  const streams = new StreamGeneration();
  const aIsCurrent = streams.begin();
  assert.equal(aIsCurrent(), true);
  // Merely viewing a demo/report does not begin or invalidate a stream.
  assert.equal(aIsCurrent(), true);
  const bIsCurrent = streams.begin();
  assert.equal(aIsCurrent(), false);
  assert.equal(bIsCurrent(), true);
  streams.invalidate();
  assert.equal(bIsCurrent(), false);
});

test("closed streams ignore already-queued events and open notifications", () => {
  const previous = globalThis.EventSource;
  let source;
  class FakeEventSource {
    static CLOSED = 2;
    listeners = new Map();
    constructor() { source = this; this.readyState = 1; }
    addEventListener(type, callback) { this.listeners.set(type, callback); }
    close() { this.readyState = FakeEventSource.CLOSED; }
    emit(eventType, payload) { this.listeners.get(eventType)?.({ data: JSON.stringify(payload) }); }
  }
  globalThis.EventSource = FakeEventSource;
  try {
    let count = 0;
    const callback = () => { count += 1; };
    const cleanup = subscribeResearchStream("run_1", {
      onEvent: callback, onComplete: callback, onError: callback, onCancelled: callback,
      onLost: callback, onConnectionChange: callback
    });
    source.emit("step_logged", { event_type: "step_logged" });
    assert.equal(count, 2); // one event plus its connection notification
    cleanup();
    source.emit("step_logged", { event_type: "step_logged" });
    source.emit("end", { status: "completed" });
    source.onopen();
    source.onerror();
    assert.equal(count, 2);
  } finally { globalThis.EventSource = previous; }
});
