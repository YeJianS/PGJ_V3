/* Pure report calculations. A record is one student's response to one field. */
const ReportMetrics = (() => {
  const key = (...parts) => JSON.stringify(parts);
  const pct = (x, n) => n ? (100 * x / n).toFixed(1).replace(/\.0$/, "") + "%" : "—";
  function totals(fields) {
    let right = 0, wrong = 0, pending = 0;
    for (const f of fields) {
      if (f.verdict === "correct") right++;
      else if (f.verdict === "incorrect") wrong++;
      else pending++;
    }
    return summary(right, wrong, pending);
  }
  function summary(right, wrong, pending) {
    const n = right + wrong;
    return {right, wrong, pending, n, all:n + pending, rate:n ? right / n : null,
      accuracy:pct(right,n), waiting:pct(pending,n + pending)};
  }
  function prepare(data) {
    const bank = new Map();
    for (const q of data.bank) {
      for (const id of q.field_ids) bank.set(key(q.page,q.answer_key_sha256,id), q);
    }
    const students = new Map(data.students.map(s => [s.id, s]));
    for (const p of data.pages) {
      for (const r of p.results) {
        r.student = students.get(r.student_id);
        r.stats = totals(r.fields);
        for (const f of r.fields) {
          f.slot = f.number && f.position ? f.number+"·"+f.position : f.field_id;
          f.unversioned = !r.answer_key_sha256;
          const identity = f.cell_id || f.field_id;
          f.cell = f.unversioned ? key(p.page,null,identity,r.student_id)
            : key(p.page,r.answer_key_sha256,identity);
          f.page = p.page;
          f.sid = r.student_id;
          f.photo = r.photo_url;
          f.q = r.key_status === "matched" ? bank.get(key(p.page,r.answer_key_sha256,f.field_id)) : undefined;
          f.knowledge = f.knowledge?.length ? f.knowledge : f.q?.knowledge || [];
          f.competencies = f.competencies?.length ? f.competencies : f.q?.competencies || [];
        }
      }
      p.byId = new Map(p.results.map(r => [r.student_id,r]));
      p.fields = p.results.flatMap(r => r.fields);
    }
    const seen = new Set(data.pages.map(p=>p.page));
    const unused = [...new Set(data.bank.map(q=>q.page))].filter(n=>!seen.has(n)).sort((a,b)=>a-b);
    return {...data, unused, byId:students, fields:data.pages.flatMap(p => p.fields)};
  }
  // Unassigned pages are searchable, but never imply a missing assignment in trends.
  function pageFor(data, number) {
    const existing=data.pages.find(p=>p.page===number);
    if (existing || !data.unused.includes(number)) return existing;
    const results=data.students.map(student=>({student, student_id:student.id, state:"missing",
      fields:[], submissions:[], stats:totals([])}));
    return {page:number, uncollected:true, results, fields:[],byId:new Map(results.map(r=>[r.student_id,r]))};
  }
  // Calendar weeks in Beijing time, independent of the browser's own timezone.
  function periods(pages) {
    const groups=new Map();
    const day=86400000;
    const iso=t=>new Date(t).toISOString().slice(0,10);
    for (const p of pages) {
      const local=(p.captured_at+8*3600)*1000;
      const monday=local-((new Date(local).getUTCDay()+6)%7)*day;
      const name=iso(monday)+" 至 "+iso(monday+6*day);
      if (!groups.has(name)) groups.set(name,[]);
      groups.get(name).push(p);
    }
    return groups;
  }
  function group(fields, dimension) {
    const groups = new Map();
    for (const f of fields) {
      const values = f[dimension];
      for (const value of new Set(Array.isArray(values) ? values : [values])) {
        if (!value) continue;
        if (!groups.has(value)) groups.set(value,[]);
        groups.get(value).push(f);
      }
    }
    return [...groups].map(([name,items]) => {
      const wrong = items.filter(f => f.verdict === "incorrect");
      return {name, items, wrong, people:new Set(wrong.map(f => f.sid)).size, stats:totals(items)};
    }).sort((a,b) => b.people-a.people || b.stats.wrong-a.stats.wrong || b.stats.pending-a.stats.pending);
  }
  function status(r) {
    if (r.stats.wrong) return "wrong";
    if (r.stats.pending || r.state === "review") return "review";
    // Older objective runs may have neither recorded exclusions nor proof of coverage.
    if (r.stats.right) return r.coverage_unknown || (r.excluded ?? r.objective_only) ? "partial" : "clean";
    return r.state;
  }
  function comparable(fields, peer) {
    // Do not compare disjoint subsets when one side has only pending records.
    const common = new Set();
    for (const f of fields) {
      const c=peer.get(f.cell);
      if ((c?.correct||c?.incorrect) && f.verdict!=="uncertain") common.add(f.cell);
    }
    const own = fields.filter(f => common.has(f.cell));
    let right = 0, wrong = 0, pending = 0;
    for (const id of common) {
      const c = peer.get(id);
      right += c.correct || 0;
      wrong += c.incorrect || 0;
      pending += c.uncertain || 0;
    }
    return [totals(own), summary(right,wrong,pending)];
  }
  function baseline(fields, own) {
    const ids = new Set(own.filter(f=>!f.unversioned && f.verdict!=="uncertain").map(f => f.cell));
    return fields.filter(f => ids.has(f.cell));
  }
  return {key,pct,totals,prepare,pageFor,periods,group,status,comparable,baseline};
})();
if (typeof module !== "undefined") module.exports = ReportMetrics;
