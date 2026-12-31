const test = require("node:test");
const assert = require("node:assert/strict");
const M = require("../src/pgj/report_metrics.js");

test("weekly report changes at Monday midnight in Beijing",()=>{
  const times=["2026-12-13T15:59:59Z","2026-12-13T16:00:00Z","2026-12-19T12:00:00Z"];
  const weeks=M.periods(times.map(t=>({captured_at:Date.parse(t)/1000})));
  assert.equal(weeks.size,2);
  assert.equal(weeks.get("2026-12-14 至 2026-12-20").length,2);
});

const field = (cell, verdict, sid="a") => ({cell, verdict, sid});
const demo = (sha="sha", status="matched") => M.prepare({
  students: [{id:"a"}, {id:"b"}],
  bank: [1,2].map(page=>({page,answer_key_sha256:"sha",field_ids:["q"],knowledge:["分组"]})),
  pages: [{page:1,results:["a","b"].map((student_id,i)=>({
    student_id,answer_key_sha256:sha,key_status:status,
    fields:[{field_id:"q",number:"2",position:3,verdict:i?"incorrect":"correct"}],
  }))}],
});

test("an equation and its standalone first field do not share a comparison cell",()=>{
  const rows = ["a","b"].map((student_id,i)=>({student_id,answer_key_sha256:"sha",key_status:"matched",
    fields:[{field_id:"x",cell_id:i?"unit:xyz":undefined,number:"1",position:2,verdict:"incorrect"}]}));
  const bank = [{page:1,answer_key_sha256:"sha",field_ids:["x","y"]}];
  const data = M.prepare({students:[{id:"a"},{id:"b"}],pages:[{page:1,results:rows}],bank});
  const [part, unit] = data.fields;
  assert.notEqual(part.cell,unit.cell);
  assert.equal(unit.q,bank[0]);
  assert.equal(unit.cell,M.key(1,"sha","unit:xyz"));
});

test("only judged fields enter the denominator, including zero correct",()=>{
  const s=M.totals([field("a","uncertain"),field("b","incorrect")]);
  assert.equal(s.accuracy,"0%");
  assert.equal(s.waiting,"50%");
  assert.equal(M.totals([field("a","uncertain")]).accuracy,"—");
  assert.equal(M.totals([]).waiting,"—");
});

test("one person can have multiple errors without inflating the affected headcount",()=>{
  const fields=["a","a","b"].map(sid=>({...field("f","incorrect",sid),knowledge:["A","A","B"]}));
  const groups=M.group(fields,"knowledge");
  assert.equal(groups.length,2);
  assert.equal(groups[0].people,2);
  assert.equal(groups[0].stats.wrong,3);
});

test("frozen version required for grouping or using current bank content",()=>{
  const ok=demo();
  assert.equal(M.group(ok.fields,"cell").length,1);
  assert.equal(ok.fields[0].slot,"2·3");
  assert.deepEqual(ok.fields[0].knowledge,["分组"]);
  const changed=demo("old","changed");
  assert.equal(changed.fields[0].q,undefined);
  const unknown=demo("","unknown");
  assert.equal(M.group(unknown.fields,"cell").length,2);
  assert.equal(M.baseline(unknown.fields,unknown.fields).length,0);
});

test("cross-class comparison excludes pending-only and unmatched positions on both sides",()=>{
  const peer=new Map([["x",{uncertain:4}],["y",{incorrect:2}],["z",{correct:2,incorrect:1,uncertain:1}]]);
  const disjoint=[field("x","correct"),field("y","uncertain"),field("other","incorrect")];
  assert.deepEqual(M.comparable(disjoint,peer).map(s=>s.n),[0,0]);
  const own=[...disjoint,field("z","correct"),field("z","incorrect","b"),field("z","uncertain","c")];
  const [l,r]=M.comparable(own,peer);
  assert.equal(l.accuracy,"50%");
  assert.equal(r.accuracy,"66.7%");
  assert.equal(r.all,4);
  assert.equal(l.all,3);
  assert.deepEqual(M.baseline(own,[disjoint[1]]),[]);
});

test("an approved uncollected page does not alter overall coverage",()=>{
  const data=demo();
  assert.equal(M.pageFor(data,2).results.filter(r=>r.state==="missing").length,2);
  assert.equal(M.pageFor(data,3),undefined);
  assert.equal(data.pages.length,1);
  assert.equal(data.fields.length,2);
});

test("a correct objective page counts as clean only with confirmed full coverage",()=>{
  const stats=M.totals([field("z","correct")]);
  assert.equal(M.status({stats,objective_only:true,excluded:0}),"clean");
  assert.equal(M.status({stats,objective_only:true,excluded:0,coverage_unknown:true}),"partial");
  assert.equal(M.status({stats,objective_only:true,excluded:16}),"partial");
  assert.equal(M.status({stats,excluded:1}),"partial");
  // Older objective responses may not have supplied a coverage count.
  assert.equal(M.status({stats,objective_only:true}),"partial");
  assert.equal(M.status({stats}),"clean");
});

test("incomplete or unassessed pages retain errors, review and ungraded states",()=>{
  const base={objective_only:true,excluded:3};
  assert.equal(M.status({...base,stats:M.totals([field("a","incorrect")])}),"wrong");
  assert.equal(M.status({...base,stats:M.totals([field("b","uncertain")])}),"review");
  assert.equal(M.status({...base,stats:M.totals([]),state:"ungraded"}),"ungraded");
  assert.equal(M.status({...base,excluded:0,stats:M.totals([field("z","correct")]),state:"review"}),"review");
  assert.equal(M.status({stats:{wrong:2,pending:1}}),"wrong");
});
