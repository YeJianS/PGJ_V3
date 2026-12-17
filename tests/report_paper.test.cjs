// node --test tests/report_paper.test.cjs
"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { create, matchQuestions, sheet } = require("../src/pgj/report_paper.js");

function example(id, extra = {}) {
  return {
    id: String(id), page: 4, title: "算一算", field_ids: [`f${id}`], type: "口算",
    stem: "请计算", prompt: `${id}＋2＝（　　）`, answer: String(id + 2), printable: true,
    knowledge_ids: ["k1"], knowledge: ["加法"], competency_ids: ["c1"], competencies: ["运算能力"],
    ...extra,
  };
}
const identifiers = result => result.items.map(q => q.id);

test("recommend only printable, tagged alternatives of the same type, excluding all originals", () => {
  const original = example(1);
  const duplicate = example(2, {prompt:"（2）１ + 2 = ()", stem:"直接写出得数"});
  const bank = [
    original, duplicate, example(3, {printable:false}), example(4, {answer:""}),
    example(5, {type:"等式填空"}), example(6, {knowledge_ids:["other"], competency_ids:["other"]}),
    example(7), example(8, {prompt:"7 + 2 = ()"}), example(9), example(10),
  ];
  const result = matchQuestions(bank, [original, example(9), {id:"10"}]);
  assert.deepEqual(identifiers(result), ["7"]);
  assert.equal(result.limit, 6);
  assert.equal(result.unmatched, 1);
  assert.equal(result.reasons.get("7"), "同知识点与素养");
  assert.equal(matchQuestions(bank, []).items.length, 0);
});

test("shared knowledge precedes competency-only matches and multiple mistakes take turns", () => {
  const wrong = [example(1), example(2, {knowledge_ids:["k2"]})];
  const bank = [
    example(3, {knowledge_ids:["k3"]}), example(4), example(5),
    example(6, {knowledge_ids:["k2"], competency_ids:["c2"]}),
  ];
  const result = matchQuestions(bank, wrong, 10);
  assert.deepEqual(identifiers(result), ["4","6","5","3"]);
  assert.equal(result.reasons.get("6"), "同知识点");
  assert.equal(result.reasons.get("3"), "同素养");
  assert.equal(result.origins.get("6"), wrong[1]);
  assert.equal(result.unmatched, 0);
  assert.deepEqual(identifiers(matchQuestions(bank, wrong, 2)), ["4","6"]);
  assert.deepEqual(identifiers(matchQuestions(bank, wrong, 6)), identifiers(result));
});

test("focused practice stays within the chosen topic and excludes the student's other mistakes", () => {
  const bank = [
    example(1), example(2),
    example(3, {knowledge_ids:["k2"], knowledge:["减法"]}),
    example(4, {competency_ids:["c2"], competencies:["应用意识"]}),
    example(5),
  ];
  const p = create(bank);
  p.recommend([bank[0]], "练习", 6, [bank[1], {prompt:bank[4].prompt}], ["knowledge","加法"]);
  const h = harness(p);
  assert.equal(p.count(), 1);
  assert.match(h.html("current"), /4＋2/);
  assert.match(h.root.innerHTML, /限选知识点「加法」/);
  assert.match(h.html("count"), /符合 4 题/);
  p.recommend([bank[0]], "练习", 6, [bank[1], bank[4]], ["competencies","运算能力"]);
  p.render(h.root);
  assert.equal(p.count(), 1);
  assert.match(h.html("current"), /3＋2/);
  assert.match(h.root.innerHTML, /限选素养「运算能力」/);
});

test("missing and stale versions can exclude duplicates but never supply matching tags", () => {
  const bank = [example(1, {answer_key_sha256:"current"}), example(2), example(3)];
  const p = create(bank);
  p.recommend([example(1, {answer_key_sha256:"old"}), example(9)], "练习");
  assert.equal(p.count(), 0);
  p.recommend([bank[0], {prompt:bank[1].prompt}], "练习");
  assert.equal(p.count(), 1);
  assert.match(harness(p).html("current"), /3＋2/);
});

test("context disambiguates word problems, labels back up missing IDs, empty tags never match", () => {
  const q = example(1, {type:"应用题", stem:"有 3 本书，又买了 4 本。", prompt:"一共有多少本书？"});
  const alternative = {...q, id:"2", stem:"有 5 本书，又买了 2 本。", knowledge_ids:[]};
  const wrong = {...q, competency_ids:[], competencies:[]};
  assert.deepEqual(identifiers(matchQuestions([q, alternative], [wrong])), ["2"]);
  assert.equal(matchQuestions([q, alternative], [{...wrong, knowledge_ids:[], knowledge:[]}]).unmatched, 1);
});

test("student copy never includes the answer, source or HTML from draft and question text", () => {
  const settings = {columns:2, space:2, title:"巩固题 <img src=x>"};
  const items = [
    example(1, {answer:"教师专用解答", stem:"<script>alert(1)</script>"}),
    example(2), example(3),
  ];
  const student = sheet(items, settings, false);
  assert.doesNotMatch(student, /教师专用解答|算一算|<script>|<img|参考答案/);
  assert.match(student, /&lt;script&gt;/);
  assert.match(student, /padding-bottom:4em/);
  assert.equal(student.match(/class="ppr-line"/g).length, 2);
  assert.equal(student.match(/<b>\d\.<\/b>/g).length, 3);
  const key = sheet(items, settings, true);
  assert.match(key, /教师专用解答/);
  assert.match(key, /第 4 页 · 算一算/);
  assert.match(key, /参考答案/);
});

// Minimal render targets for exercising the exact input and click handlers
// without a DOM dependency or a real browser print job.
function harness(controller) {
  const targets = new Map();
  function target(key) {
    if (!targets.has(key)) targets.set(key, {});
    return targets.get(key);
  }
  const root = {querySelector: target};
  controller.render(root);
  return {
    root, html: key => target(".ppr-" + key).innerHTML,
    click: (ppr, pprId = "") => target(".ppr").onclick({
      target: {closest: () => ({dataset: {ppr, pprId}})},
    }),
    search: (pprFilter, value) => target(".ppr").oninput({target:{dataset:{pprFilter}, value}}),
  };
}

test("filters, batch selection, pagination, ordering, preview and removal share one draft", () => {
  const counts = [], messages = [];
  const bank = Array.from({length:11}, (_,i) => example(i + 1));
  bank[2].printable = false;
  bank[3].prompt = bank[0].prompt;
  bank[4].type = "比大小";
  bank[5].page = 7;
  const p = create(bank, msg => messages.push(msg), count => counts.push(count));
  const h = harness(p);
  h.click("all");
  assert.equal(p.count(), 6);
  h.click("next");
  assert.match(h.html("catalog"), /11＋2/);
  h.search("page", "7");
  assert.match(h.html("count"), /符合 1 题/);
  assert.match(h.html("catalog"), /6＋2/);
  h.click("reset");
  h.search("keyword", "11 + 2");
  assert.match(h.html("count"), /符合 1 题/);
  h.click("add", "11");
  assert.equal(p.count(), 7);
  h.click("up", "2");
  h.click("student");
  const preview = h.html("current");
  assert.ok(preview.indexOf("2＋2") < preview.indexOf("1＋2"));
  h.click("edit");
  h.click("remove", "11");
  assert.equal(p.count(), 6);
  assert.deepEqual(counts, [6,7,6]);
  p.add(bank[0]);
  p.add(bank[2]);
  p.add({id:"outside-bank"});
  assert.equal(messages.length, 3);
  p.filter({type:"比大小", knowledge:"加法", competencies:"运算能力"});
  p.render(h.root);
  assert.match(h.html("count"), /符合 1 题/);
  assert.match(h.html("catalog"), /5＋2/);
});

test("recommendations explain shortages, preserve prior selections and print isolated documents", t => {
  const bank = [example(1), example(2), example(3, {printable:false})];
  const p = create(bank);
  p.add(bank[0]);
  p.recommend([bank[0]], "<i>练习对象</i>");
  const h = harness(p);
  assert.match(h.root.innerHTML, /还差 5 题/);
  assert.match(h.root.innerHTML, /&lt;i&gt;/);
  assert.match(h.html("current"), /2＋2/);
  const frames = [];
  t.after(() => { delete global.document; delete global.window; });
  global.document = {
    createElement: name => {
      assert.equal(name, "iframe");
      return {style:{}, setAttribute(){}};
    },
    body: {append: f => frames.push(f)},
  };
  global.window = {confirm:() => true};
  h.click("print");
  h.click("key");
  assert.doesNotMatch(frames[0].srcdoc, /练习对象|参考答案|算一算/);
  assert.match(frames[1].srcdoc, /参考答案/);
  h.click("restore");
  assert.match(h.html("current"), /1＋2/);
  assert.doesNotMatch(h.html("current"), /2＋2/);
  p.recommend([{id:"unknown"}], "");
  p.render(h.root);
  assert.equal(p.count(), 0);
  assert.match(h.root.innerHTML, /匹配不足/);
  assert.match(h.html("print"), /disabled/);
});
