/* Teacher learning report. State stays in memory and is cleared at sign-out. */
window.LearningReport = (() => {
  const M = ReportMetrics;
  const tabs = {page:"当页全班", book:"整册趋势", topic:"知识点与素养", student:"学生与错题本", paper:"题库组卷"};
  const states = {clean:"全对", partial:"已批全对", wrong:"有错", review:"待核", missing:"未采集",
    archived:"已归档", grading:"批改中", error:"异常", ungraded:"未评", graded:"已批"};
  const dimensions = {knowledge:"知识点",competencies:"核心素养"};
  const root = () => document.getElementById("report");
  const label = s => [s.number && s.number+"号",s.name].filter(Boolean).join(" ") || s.id;
  const empty = msg => `<div class="rp-empty">${esc(msg)}</div>`;
  const muted = msg => `<span class="rp-muted">${esc(msg)}</span>`;
  const panel = (title, content, tools="") => `<section class="rp-panel">
    <div class="rp-row rp-heading"><h3>${esc(title)}</h3>${tools}</div>${content}</section>`;
  const btn = (text, action, value="", cls="") =>
    `<button type="button" class="${cls}" data-rp="${action}" data-v="${esc(value)}">${esc(text)}</button>`;
  function select(title, action, choices, value) {
    return `<label class="rp-select">${esc(title)} <select data-rp-select="${action}">${choices.map(([v,t]) =>
      `<option value="${esc(v)}" ${String(value)===String(v)?"selected":""}>${esc(t)}</option>`).join("")}</select></label>`;
  }
  const table = (headers,rows) => rows.length ? `<div class="rp-scroll"><table><thead><tr>${headers.map(t =>
    `<th>${esc(t)}</th>`).join("")}</tr></thead><tbody>${rows.map(row =>
      `<tr>${row.map(cell=>`<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : empty("此范围暂无记录");
  const ratio = s => `<b>${s.accuracy}</b> ${muted(s.right+"/"+s.n)}`;
  const pending = s => `${s.waiting} ${muted(s.pending+"/"+s.all)}`;
  const row = html => `<div class="rp-row">${html}</div>`;
  const defaults = () => ({tab:"page",filter:"",dimension:"knowledge",tag:"",student:"",page:null,period:"",
    peer:"",peerCells:null,mode:"grid", range:"", notebook:"",activeCell:""});
  let state = defaults(), whole, data, classes, paper, requestId=0, comparisonId=0, timer;
  let rosterRows=[], rosterObserver;
  function clearRoster() {
    ReportScan.close();
    rosterObserver?.disconnect();
    rosterRows=[];
  }
  function reset() {
    clearRoster();
    requestId++;
    comparisonId++;
    whole = data = paper = classes = null;
    state = defaults();
    _lastPageRosterRows = [];
    root().replaceChildren();
  }
  function notify(message) {
    const el = root().querySelector(".rp-notice");
    if (!el) return;
    el.textContent = message;
    clearTimeout(timer);
    timer = setTimeout(()=>el.textContent="",4500);
  }
  const url = id => "/api/classes/" + encodeURIComponent(id) + "/learning-report";
  async function load(classId=data?.class_id, workbook=data?.workbook_id) {
    clearRoster();
    const seq = ++requestId;
    comparisonId++;
    root().innerHTML = empty("正在读取班级学情…");
    try {
      const list = (await api("/api/classes")).classes;
      if (seq !== requestId) return;
      if (!list.length) { reset(); root().innerHTML=empty("暂无可查看的班级，请先在管理中创建班级。"); return; }
      if (!list.some(c=>c.id===classId)) {classId=list[0].id; workbook=null;}
      const next = await api(url(classId)+(workbook ? "?workbook_id="+encodeURIComponent(workbook) : ""));
      if (seq !== requestId) return;
      const same = data && classId===data.class_id && next.workbook_id===data.workbook_id;
      classes = list;
      if (!same) state = defaults();
      state.peer = "";
      state.peerCells = null;
      whole = data = M.prepare(next);
      if (!same || paperVersion !== bankVersion()) {
        const lost = same && paper?.count();
        paper = ReportPaper.create(data.bank,notify, updatePaperCount);
        paperVersion = bankVersion();
        if (lost) state.resetMessage = "题库版本已更新，请重新选择试题。";
      }
      if (!data.pages.some(p=>p.page===state.page) && !data.unused.includes(state.page))
        state.page=data.pages.at(-1)?.page;
      if (!data.byId.has(state.student)) state.student=data.students[0]?.id;
      render();
    } catch (e) {
      if (seq !== requestId) return;
      root().innerHTML=empty("学情加载失败，请检查班级与作业本权限后重试。")+btn("重新加载","reload");
      console.error("Learning report",e.name);
    }
  }
  let paperVersion;
  const bankVersion = () => JSON.stringify(data.bank.map(q=>[q.id,q.answer_key_sha256]));
  function updatePaperCount() {
    const b=root().querySelector('[data-rp="tab"][data-v="paper"]');
    if (b) b.textContent = tabs.paper + (paper.count() ? " · "+paper.count() : "");
  }
  async function compare(id) {
    const seq=++comparisonId;
    state.peer=id;
    state.peerCells=null;
    render();
    if (!id) return;
    try {
      const result=await api(url(id)+"?comparison=true&workbook_id="+encodeURIComponent(data.workbook_id));
      if (seq!==comparisonId) return;
      state.peerCells=new Map(result.cells.map(c=>[M.key(c.page,c.sha,c.cell_id||c.field_id),c]));
      render();
    } catch {
      if (seq!==comparisonId) return;
      state.peer="";
      render();
      notify("对照班没有这本作业本或数据暂不可用。");
    }
  }
  const page = () => M.pageFor(data,state.page);
  const peerName = () => classes.find(c=>c.id===state.peer)?.name;
  const studentLink = id => btn(label(data.byId.get(id)),"student",id,"rp-link");
  const pageLink = p => btn("第 "+p+" 页","page",p,"rp-link");
  function render() {
    clearRoster();
    const weeks=M.periods(whole.pages);
    if (!weeks.has(state.period)) state.period="";
    const analytic=["book","topic","student"].includes(state.tab);
    const subset=analytic && weeks.get(state.period);
    data=subset?{...whole,pages:subset,fields:subset.flatMap(p=>p.fields)}:whole;
    const periodSelect=analytic && weeks.size ? select("统计周期","period",
      [["","整册"],...[...weeks.keys()].reverse().map(w=>[w,w])],state.period):"";
    if (subset && !subset.some(p=>p.page===state.page)) state.page=subset.at(-1).page;
    if (state.range && !data.pages.some(p=>String(p.page)===state.range)) state.range="";
    const p=page();
    if (state.lesson!=null && p?.fields.length) {
      root().innerHTML=lessonView(p);
      return;
    }
    state.lesson=null;
    _lastPageRosterRows = (p?.results || []).map(r=>({...r,class_id:data.class_id,workbook_id:data.workbook_id,student_label:label(r.student),
      student_number:r.student.number,status:r.state}));
    const choices=data.pages.slice().reverse().map((x,i)=>[x.page,"第 "+x.page+" 页"+(!i?" · 最近":"")]);
    if (data.unused.length) {
      if (!choices.length) choices.push(["","选择已审页"]);
      choices.push(...data.unused.map(n=>[n,"第 "+n+" 页 · 未采集"]));
    }
    const pageSelect=choices.length ? select("页码","page",choices,state.page??"") : "";
    const peerSelect = classes.length>1 && data.workbook_id && ["book","topic"].includes(state.tab) ?
      select("对照班","peer",[["","不对照"],...classes.filter(c=>c.id!==data.class_id).map(c=>[c.id,c.name])],state.peer) : "";
    root().innerHTML = `<div class="rp-row rp-top">
      ${select("班级","class",classes.map(c=>[c.id,c.name]),data.class_id)}
      ${data.workbooks.length?select("作业本","workbook",data.workbooks.map(w=>[w.id,w.name]),data.workbook_id):""}
      ${state.tab==="page" ? pageSelect : periodSelect+peerSelect}
      <span class="rp-spacer"></span>${state.tab==="page"&&p?.fields.length?btn("匿名讲评","lesson",0,"primary"):""}
      ${btn("刷新","refresh")}${btn(document.fullscreenElement?"退出全屏":"全屏","full")}
      </div><div class="rp-row rp-tabs">${Object.entries(tabs).map(([id,name])=>
        btn(name,"tab",id,state.tab===id?"active":"")).join("")}</div>
      <div role="status" class="rp-notice"></div><div id="rp-body"></div>`;
    updatePaperCount();
    const body = $("rp-body");
    if (state.tab==="paper") paper.render(body);
    else {
      const view = {page:pageView, book:bookView, topic:topicView, student:studentView}[state.tab];
      body.innerHTML = view() + `<p class="rp-muted rp-note">整册只统计有采集记录的页，按在籍名单、每人每页首份有效记录及教师复核结果计算。每格代表一个解答位，同一算式的多个空合并后只计一格。正确率 = 对格 ÷ 已判对错格，待核率 = 待核格 ÷（已判对错格 + 待核格）。未批项、归档和未采集不计分。“—”表示没有可计算的样本。“已批全对”只表示已批的作答全部正确。</p>`;
    }
    const roster=body.querySelector(".rp-roster");
    if (roster) mountRoster(roster);
    if (state.resetMessage) {notify(state.resetMessage);delete state.resetMessage;}
  }

  const source = f => "P"+f.page+" · "+(f.number ? "第"+f.number+"题" : f.field_id)+
    (f.position?" 第"+f.position+"空":"")+(f.unversioned?"（版本不明）":"");
  function promptFor(f) {
    return [...new Set([f.q?.stem, f.q?.prompt || f.prompt].filter(Boolean))].join(" ") || f.title || "请查看原图";
  }
  const answerFor = f => f.answer || f.q?.answer || "无匹配版本，请核对原图";
  function lessonView(p) {
    // Limit projection to structured exercises and counts. Even a free-text
    // wrong answer could identify a child, so never project response text.
    const questions=M.group(p.fields.filter(f=>f.q),"cell");
    const full=btn(document.fullscreenElement?"退出全屏":"全屏","full");
    const close=btn("结束讲评，显示名单","endLesson");
    const bar=row(`<b>第 ${p.page} 页 · 匿名讲评</b><span class="rp-spacer"></span>`+full+close);
    if (!questions.length) return bar+empty("没有匹配到同版本已审题面，无法投屏。");
    const index=Math.min(state.lesson,questions.length-1);
    const g=questions[index], f=g.items[0], q=f.q;
    const controls=(index?btn("上一题","lesson",index-1):"")+btn(state.reveal?"隐藏答案":"揭示答案","reveal","","primary")+
      (index+1<questions.length?btn("下一题","lesson",index+1):"");
    const message=state.reveal ? "参考答案　"+(q.answer||"暂无") : "先独立思考，再说一说你的方法。";
    return bar+`<section class="rp-lesson">
      <div class="rp-row">${esc(source(f))} · ${index+1} / ${questions.length} 个作答位
        <span class="rp-spacer"></span>${g.stats.wrong} / ${g.stats.n} 人错 · ${g.stats.pending} 人待核</div>
      <p>${esc(promptFor(f))}</p>
      ${q.figure_url?`<img alt="题目配图" src="${esc(q.figure_url)}">`:""}
      ${!q.printable?muted("请结合纸质作业本原题讲评 · "+q.reason):""}
      <div class="rp-reveal">${esc(message)}</div>
      ${row(controls)}
    </section>`;
  }
  const photo = (url,title="查看原图") => url ? btn(title,"photo",url,"rp-link") : "";
  const tagButtons = f => Object.entries(dimensions).map(([d,name])=>
    f[d].map(t=>btn(name+" · "+t,d,t,"rp-tag")).join("")).join("");
  const wrongLiteral = f => (f.assembled ? "分空合成 " : "") + (f.literal.trim() || "未记录作答");
  function common(g) {
    const counts=new Map();
    for (const f of g.wrong) counts.set(wrongLiteral(f),(counts.get(wrongLiteral(f))||0)+1);
    return [...counts].sort((a,b)=>b[1]-a[1]).slice(0,3)
      .map(([v,n])=>`「${v}」${n} 人`).join("、");
  }
  function questionDetail(g) {
    const f=g.wrong[0] || g.items.find(x=>x.verdict==="uncertain") || g.items[0];
    return `<div class="rp-detail">
      <b>${esc(source(f))}</b>　${esc(promptFor(f))}
      <p>参考答案　<strong>${esc(answerFor(f))}</strong></p>
      ${row(tagButtons(f))}
      <p>错答分布　${esc(common(g)||"无已判错答")}</p>
      ${g.wrong.length?row("答错学生 "+g.wrong.map(x=>studentLink(x.sid)).join("")):""}
      ${g.stats.pending?row("还需核对 "+g.items.filter(x=>x.verdict==="uncertain").map(x=>studentLink(x.sid)).join("")):""}
      ${row(photo(f.photo,label(data.byId.get(f.sid))+" · 原图")+(f.q ? btn("同题型选题","similar",f.q.id)+
        (f.q.printable?btn("加入试卷","add",f.q.id,"primary"):muted(f.q.reason)):""))}</div>`;
  }
  function questionList(fields) {
    const groups=M.group(fields,"cell").filter(g=>g.stats.wrong||g.stats.pending);
    return groups.length ? groups.map((g,i)=>{
      const f=g.items[0], s=g.stats;
      return `<details class="rp-question" ${(state.activeCell?state.activeCell===g.name:i===0)?"open":""}>
        <summary><span>${esc(source(f))}　${esc(promptFor(f))}</span>
        <b>${s.wrong}/${s.n} 错 · ${s.pending} 待核</b></summary>
        ${questionDetail(g)}</details>`;
    }).join("") : empty("当前范围没有错格或待核格");
  }
  function priorities(p) {
    const groups=M.group(p.fields,"cell").filter(g=>g.people);
    const focus=groups.slice(0,4).map((g,i)=>{
      const f=g.items[0];
      return `<button class="rp-focus" data-rp="question" data-v="${esc(g.name)}">
        <span><b>${esc(source(f))}</b><strong>${g.people} / ${g.stats.n} 人错</strong></span>
        <span class="rp-truncate">${esc(promptFor(f))}</span>
        <i><i style="width:${M.pct(g.people,g.stats.n)}"></i></i>
        ${!i?muted("常见错答 "+common(g)):""}</button>`;
    }).join("");
    const pending=p.results.filter(r=>r.stats.pending).length;
    const text=groups.length ? (groups[0].people>1 ?
      "建议先讲首项，展示不同作答，请学生解释思路，再用同类题复练。" : "每处只有一人出错，可先查看个人错题，再安排个别订正。")
      : M.totals(p.fields).n?"已判格暂无错误。":"暂无已判作答。";
    const reviews=p.fields.filter(f=>f.needs_review);
    const work=reviews.length ? row(muted(`${new Set(reviews.map(f=>f.sid)).size} 人 · ${reviews.length} 格需复核，按 4 秒/格约 ${(reviews.length/15).toFixed(1)} 分钟`)) : "";
    return panel("讲评重点",focus+`<p class="rp-tip">${esc(text)}${pending?"有 "+pending+" 人待核，讲评前先核对。":""}</p>`+work,
      muted("按答错人数排序"));
  }
  function statusText(r) {
    const a=[];
    if (r.stats.wrong) a.push(r.stats.wrong+"错");
    if (r.stats.pending) a.push(r.stats.pending+"待核");
    if (!a.length) a.push(states[M.status(r)] || "未评");
    return a.join(" · ");
  }
  const omitted = r => r.excluded ? "未批"+r.excluded+"处" : "";
  function resultTools(r) {
    return row(photo(r.photo_url)+(r.archive_url && r.archive_url!==r.photo_url ? photo(r.archive_url,"归档图"):"")+
      (r.submission_id ? btn("改页码","correct",r.submission_id)+btn("改学号","reassign",r.student_id):""));
  }
  // A question may contain both wrong and undecided answers. Count it once in each group.
  function rosterGrade(r) {
    const parts=[];
    for (const [verdict,text,cls] of [["incorrect","错","wrong"],["uncertain","待定","review"]]) {
      const fields=r.fields.filter(f=>f.verdict===verdict);
      if (!fields.length) continue;
      const numbers=new Set(fields.map(f=>f.number).filter(Boolean));
      const count=fields.every(f=>f.number) ? numbers.size+"题" : fields.length+"格";
      parts.push(`<strong class="rp-grade-${cls}">${text}${count}</strong>`);
    }
    if (!parts.length) parts.push(esc(states[M.status(r)] || "未评"));
    if (r.excluded || r.coverage_unknown) parts.push(muted(omitted(r) || "仅批客观题"));
    if (r.submissions.length>1) parts.push(`<span class="rp-copies">×${r.submissions.length}</span>`);
    return parts.join(" ");
  }
  function rosterRow(r) {
    const id=esc(r.student_id), name=r.student.name || "未命名";
    const action=r.photo_url ? `data-rp="scan" data-v="${id}"` : "";
    const hint=r.state==="archived" ? "查看教师已批归档图" : "查看当页作业";
    const student=action ? `<button type="button" ${action} aria-label="${esc(label(r.student))} · ${hint}">${esc(name)}</button>` : esc(name);
    const archive=r.archive_url ? `<button type="button" data-rp="archive" data-v="${id}"
      title="查看教师已批归档图" aria-label="${esc(label(r.student))} · 查看归档图">是</button>` : (r.state==="missing"?"—":"否");
    return `<tr class="rp-seat is-${M.status(r)}" ${action}
      title="${esc([label(r.student),action?hint:"未采集",scope(r)].filter(Boolean).join(" · "))}">
      <td>${esc(r.student.number)}</td><td>${student}</td>
      <td>${rosterGrade(r)}</td><td>${archive}</td></tr>`;
  }
  function mountRoster(host) {
    // Split down the columns, in the same order as the collector. Resize only this table.
    let last=0;
    const paint=()=>{
      if (!host.isConnected || !host.clientWidth) return;
      const columns=host.clientWidth>=1000 ? 3 : host.clientWidth>=650 ? 2 : 1;
      if (last===columns) return;
      last=columns;
      const size=Math.ceil(rosterRows.length/columns), groups=[];
      for (let i=0;i<rosterRows.length;i+=size) {
        groups.push(`<table aria-label="当页全班第 ${groups.length+1} 栏"><colgroup><col><col><col><col></colgroup>
          <thead><tr><th>学号</th><th>姓名</th><th>批改结果</th><th title="教师已批页是否已归档">落库</th></tr></thead>
          <tbody>${rosterRows.slice(i,i+size).map(rosterRow).join("")}</tbody></table>`);
      }
      host.style.setProperty("--columns",columns);
      host.innerHTML=groups.join("");
    };
    paint();
    rosterObserver=new ResizeObserver(paint);
    rosterObserver.observe(host);
  }
  function seats(p) {
    const filters=[["","全部",()=>true],["wrong","有错",r=>r.stats.wrong],["review","待定",r=>r.stats.pending],
      ["ok","已判无错",r=>["clean","partial"].includes(M.status(r))],
      ["missing","未采集",r=>r.state==="missing"],["archived","归档",r=>r.archived],
      ["other","未评/处理中",r=>["ungraded","grading","error"].includes(r.state)],
      ["dup","重复",r=>r.submissions.length>1]];
    const filtered=p.results.filter(filters.find(([k])=>k===state.filter)[2])
      .sort((a,b)=>String(a.student.number).localeCompare(String(b.student.number),"zh-CN",{numeric:true}));
    const buttons=filters.map(([k,t,test])=>{
      const n=p.results.filter(test).length;
      return n||!k||state.filter===k ? btn(t+" "+n,"filter",k,state.filter===k?"active":"") : "";
    }).join("");
    const grid=state.mode==="grid";
    if (grid) rosterRows=filtered;
    const list=()=>table(["学生","状态","已判正确率","对 / 错 / 待核","错题与范围","原图与更正"],filtered.map(r=>[
      studentLink(r.student_id),esc(statusText(r))+(r.submissions.length>1?btn("重复 ×"+r.submissions.length,"reassign",r.student_id):""),
      ratio(r.stats),[r.stats.right,r.stats.wrong,r.stats.pending].join(" / "),
      esc([...new Set(r.fields.filter(f=>f.verdict==="incorrect").map(f=>source(f)))].join("、"))+
        muted(scope(r)),resultTools(r)]));
    const help=grid ? "单击学生所在行看当页作业。落库指教师已批页归档，点“是”看归档图。"
      : "点击姓名查看个人学情。对、错和待核按作答格统计。";
    const tools=btn(grid?"明细与更正":"返回一页表","mode")+
      (p.fields.some(f=>f.needs_review)?btn("去审核本页","review","","primary"):"");
    return `<section class="rp-panel rp-overview">
      <div class="rp-row rp-heading"><h3>第 ${p.page} 页 · ${grid?"全班一页表":"明细与更正"}</h3>
        <div class="rp-row rp-filters">${buttons}</div>${row(tools)}</div>
      ${!filtered.length ? empty("没有符合条件的学生") : grid ? '<div class="rp-roster"></div>' : list()}
      <div class="rp-muted">${help}有错与待定可重叠，× 表示提交份数。未采集不等于未完成。</div>
    </section>`;
  }
  function scope(r) {
    return r.omission_note || omitted(r) || (r.coverage_unknown ? "仅批客观题，未记录整页覆盖情况" : "");
  }
  const captured = p => p.results.filter(r=>r.state!=="missing").length;
  function pageView() {
    const p=page();
    if (!p) return empty("这本作业本暂无采集记录，可先到题库查看已审试题。")+btn("查看题库","tab","paper");
    if (p.uncollected) return panel("全页尚未采集",muted("本页已有已审试题，尚无采集记录，未计入整册统计。")+
      btn("查看本页题库","bankPage",p.page))+seats(p);
    return seats(p)+`<div class="rp-split">`+
      panel("逐题讲评 · 错答与待核",questionList(p.fields),row(muted("每行对应一个作答位，分母为已判人数")+
        (p.fields.some(f=>f.verdict==="incorrect")?btn("按本页错题配练","classPractice","","primary"):"")))+
      priorities(p)+"</div>"+
      panel("逐格热力图",heatmap(p));
  }
  function heatmap(p) {
    const cells=[...new Map(p.fields.filter(f=>!f.unversioned).map(f=>[f.cell,f])).values()];
    const unknown=p.fields.filter(f=>f.unversioned).length;
    const note=unknown?muted(unknown+" 格缺少历史版本，未做同位合并，可在个人记录查看。"):"";
    if (!cells.length) return note+empty("暂无可展示的作答位");
    const titles=cells.map(f=>`<th title="${esc(promptFor(f))}">${esc(f.slot)}</th>`).join("");
    return note+muted("题号 · 空序，悬停查看题面或作答。✓ 对　× 错　? 待核　— 无记录")+
      `<div class="rp-scroll rp-heat"><table><thead><tr><th>学生 / 题号</th>${titles}</tr></thead>
      <tbody>${p.results.map(r=>{
        const fields=new Map(r.fields.map(f=>[f.cell,f]));
        return `<tr><td>${studentLink(r.student_id)}</td>${cells.map(c=>{
          const f=fields.get(c.cell);
          return f?`<td class="is-${f.verdict}" title="${esc(promptFor(f)+" · "+wrongLiteral(f))}">${{correct:"✓",incorrect:"×",uncertain:"?"}[f.verdict]}</td>`:"<td>—</td>";
        }).join("")}</tr>`;
      }).join("")}</tbody></table></div>`;
  }

  // Each point has its own denominator. Missing points break the line.
  function trend(rows, a, b) {
    if (!rows.some(r=>r.left.n||r.right?.n)) return empty("没有可比较的已判格");
    const width=Math.max(Math.min(900,root().clientWidth-40),rows.length*74+72,300);
    const x=i=>rows.length===1?width/2:52+i*(width-84)/(rows.length-1);
    const y=v=>180-148*v;
    const guides=[0,.25,.5,.75,1].map(t=>`<text x="3" y="${y(t)+4}">${100*t}%</text>
      <line x1="45" y1="${y(t)}" x2="${width-10}" y2="${y(t)}" stroke="#dfe8ee"/>`).join("");
    const ticks=rows.map((r,i)=>`<text text-anchor="middle" x="${x(i)}" y="205">P${r.page}</text>`).join("");
    function series(k,color,name) {
      let last;
      return rows.map((r,i)=>{
        const v=r[k];
        if (!v?.n) {last=null;return "";}
        const point=[x(i),y(v.rate)];
        const other=k==="left"?r.right:r.left;
        const above=!other?.n||v.rate>other.rate||(v.rate===other.rate&&k==="left");
        const line=last?`<line x1="${last[0]}" y1="${last[1]}" x2="${point[0]}" y2="${point[1]}" stroke="${color}" stroke-width="2.6" ${k==="right"?'stroke-dasharray="5 4"':""}/>`:"";
        last=point;
        return line+`<circle cx="${point[0]}" cy="${point[1]}" r="${k==="left"?4:6}" fill="${color}"><title>${esc(name)} · P${r.page}　${v.right}/${v.n} · 待核 ${v.pending}</title></circle>
          <text text-anchor="middle" x="${point[0]}" y="${point[1]+(above?-10:16)}" fill="${color}">${v.accuracy}</text>`;
      }).join("");
    }
    return row(`<strong class="rp-left">● ${esc(a)}</strong>${b?`<strong class="rp-right">┄ ${esc(b)}</strong>`:""}`+
      muted("按各页首次采集时间排列 · 缺少已判格时断线"))+
      `<div class="rp-scroll rp-chart"><svg role="img" aria-label="逐页正确率趋势" viewBox="0 0 ${width} 216" style="min-width:${width}px">
      ${guides}${ticks}${b?series("right","#ac620a",b):""}${series("left","#076b83",a)}</svg></div>`;
  }
  function peerPair(fields) {
    return state.peerCells ? M.comparable(fields,state.peerCells) : [M.totals(fields)];
  }
  function comparisonNote() {
    if (!state.peer) return "";
    if (!state.peerCells) return empty("正在加载对照班…");
    return `<p class="rp-tip">折线与对照列仅比较同册、同页、同版本且两班都有已判记录的作答位。按本班首次采集日期选页，对照班完成时间可能不同。各班按已判格加权。</p>`;
  }
  const date = p => new Date((p.captured_at+8*3600)*1000).toISOString().slice(0,10);
  function pageTrend(fields) {
    const byPage=new Map(M.group(fields,"page").map(g=>[g.name,g.items]));
    const rows=data.pages.map(p=>{
      const items=byPage.get(p.page)||[];
      const [left,right]=peerPair(items);
      return {page:p.page,p,left,right,items};
    });
    const peer=state.peerCells;
    return comparisonNote()+trend(rows,peer?"本班 · 共同作答位":"本班",peer?peerName():"")+
      table(["页码","首次采集","全页采集","本班正确率","本班待核率","本班错格",
        ...(peer?["共同位 · 本班",peerName()+" · 正确率",peerName()+" · 待核率"]:[])],
        rows.slice().reverse().map(({p,left,right,items})=>{
          const s=M.totals(items);
          return [pageLink(p.page),date(p),captured(p)+"/"+p.results.length,ratio(s),pending(s),s.wrong,
            ...(peer?[ratio(left),ratio(right),pending(right)]:[])];
        }));
  }
  function studentTable(fields) {
    const map=new Map(M.group(fields,"sid").map(g=>[g.name,g]));
    const list=data.students.map(s=>{
      const g=map.get(s.id);
      return {s,fields:g?.items||[],stats:g?.stats||M.totals([])};
    }).sort((a,b)=>b.stats.wrong-a.stats.wrong||b.stats.pending-a.stats.pending);
    return table(["学生","有记录页数","已判正确率","错格","待核率","同作答位班级正确率","最常出错的知识点"],
      list.map(({s,fields:items,stats})=>{
        const weak=M.group(items,"knowledge").find(g=>g.stats.wrong);
        const base=M.totals(M.baseline(fields,items));
        return [studentLink(s.id),new Set(items.map(f=>f.page)).size,ratio(stats),stats.wrong,pending(stats),ratio(base),
          weak?btn(weak.name+" · "+weak.stats.wrong+" 错","knowledge",weak.name,"rp-tag"):"—"];
      }));
  }
  function dimensionBars(fields,dimension,limit=Infinity) {
    const groups=M.group(fields,dimension);
    const missing=fields.filter(f=>!f[dimension].length).length;
    return muted(`按答错人数排序 · ${missing}/${fields.length} 格无标签 · 多标签分别统计`)+
      (groups.length ? groups.slice(0,limit).map(g=>`<button class="rp-bar ${state.tab==="topic"&&state.tag===g.name?"active":""}"
          data-rp="${dimension}" data-v="${esc(g.name)}">
          <span>${esc(g.name)} <b>${g.people} 人错</b></span>
        <i><i style="width:${M.pct(g.stats.wrong,g.stats.all)}"></i></i>
          ${muted(`错 ${g.stats.wrong}/${g.stats.n} 已判 · 待核 ${g.stats.pending}/${g.stats.all}`)}</button>`).join("") :
        empty("暂无已标注作答"));
  }
  function bookGroups() {
    const counts=new Map();
    const clean=[];
    for (const student of data.students) {
      const results=data.pages.map(p=>p.byId.get(student.id));
      if (results.every(r=>M.status(r)==="clean")) clean.push(studentLink(student.id));
      for (const r of results) {
        const key=r.stats.pending?"review":M.status(r);
        counts.set(key,(counts.get(key)||0)+1);
      }
    }
    const colors={clean:"#158366",partial:"#25899b",review:"#e7ad42",wrong:"#d76b56",archived:"#8271ba",
      missing:"#c3d1db",ungraded:"#879aad",grading:"#4695d2",error:"#aa3436"};
    let start=0;
    const n=data.pages.length*data.students.length;
    const slices=[],legend=[];
    for (const [key,count] of counts) {
      const color=colors[key]||"#79868b";
      const end=start+360*count/n;
      slices.push(`${color} ${start}deg ${end}deg`);
      start=end;
      legend.push(`<span><i style="background:${color}"></i>${states[key]}　<b>${count}</b> · ${M.pct(count,n)}</span>`);
    }
    const mix=`<div class="rp-mix"><div class="rp-ring" style="background:conic-gradient(${slices.join(",")})">
      <strong>${n} 人页</strong></div><div>${legend.join("")}</div></div>`;
    const repeat=M.group(data.fields.filter(f=>f.verdict==="incorrect"),"sid").flatMap(g=>{
      const topic=M.group(g.items,"knowledge").map(t=>({name:t.name,n:new Set(t.items.map(f=>f.page)).size}))
        .sort((a,b)=>b.n-a.n)[0];
      return topic?.n>1?[{sid:g.name,...topic}]:[];
    }).sort((a,b)=>b.n-a.n);
    const targets=repeat.length?table(["学生","重复出错知识点","涉及页数"],repeat.map(t=>[
      studentLink(t.sid),btn(t.name,"repeat",M.key(t.sid,t.name),"rp-link"),t.n])):empty("尚未发现跨页重复出错的知识点");
    return `<div class="rp-halves">${panel("完成情况 · 按人页统计",mix+muted("每人每页只计一次，有错且待核归入待核。")+
      (clean.length?`<p>每页全对 · ${clean.length} 人</p>`+row(clean.join("")):""))}
      ${panel("值得回访 · 跨页重复出错",targets,muted("每人列涉及页数最多的一项，点标签查看个人错题"))}</div>`;
  }
  function bookView() {
    const n=data.pages.length*data.students.length;
    if (!n) return empty("暂无班级作答记录");
    return panel((state.period?"周内":"整册")+"正确率走势",pageTrend(data.fields),muted("各页难度不同，请结合题型解读"))+
      bookGroups()+
      `<div class="rp-halves">${Object.entries(dimensions).map(([k,t])=>panel(t+" · 错格占全部记录比例",dimensionBars(data.fields,k,6),
        btn("查看全部","dimension",k))).join("")}</div>`+
      panel("学生横向对照",studentTable(data.fields),muted("按错格数排序 · 同位班级值包含本人"));
  }
  function topicView() {
    const d=state.dimension;
    const groups=M.group(data.fields,d);
    const g=groups.find(x=>x.name===state.tag)||groups[0];
    state.tag=g?.name||"";
    const switches=Object.entries(dimensions).map(([k,t])=>btn(t,"dimension",k,k===d?"active":"")).join("");
    const index=panel(dimensions[d]+" · 错格占全部记录比例",`<div class="rp-index">${dimensionBars(data.fields,d)}</div>`,row(switches));
    if (!g) return index;
    const examples=M.group(g.items,"cell");
    const details=panel(g.name,pageTrend(g.items),btn("按此标签选题","bankTag",g.name,"primary"));
    return `<div class="rp-topics">${index}<div>${details}</div></div>`+
      panel("同标签题目对照 · "+g.name,table(["来源","题面","题型","本班正确率","错格","待核率","典型错答"],
        examples.map(x=>{
          const f=x.items[0];
          return [pageLink(f.page),esc(promptFor(f)),esc(f.q?.type||f.kind||"—"),ratio(x.stats),x.stats.wrong,pending(x.stats),esc(common(x)||"—")];
        })))+
      panel("学生掌握情况 · "+g.name,studentTable(g.items),muted("点击学生进入该标签下的个人记录"))+
      panel("讲评与分组",questionList(g.items));
  }

  const aspect = (d,name) => M.key(d,name);
  function studentFields() {
    return data.fields.filter(f=>f.sid===state.student);
  }
  function scoped(items) {
    if (!state.notebook) return items;
    const [d,name]=JSON.parse(state.notebook);
    return items.filter(f=>f[d].includes(name));
  }
  function mistakes() {
    return scoped(studentFields()).filter(f=>f.verdict==="incorrect"&&(!state.range||f.page===Number(state.range)));
  }
  function notebook() {
    const sequence=new Map(data.pages.map((p,i)=>[p.page,i]));
    const wrong=mistakes().sort((a,b)=>sequence.get(b.page)-sequence.get(a.page));
    const s=data.byId.get(state.student);
    const pages=data.pages.slice().reverse().map(p=>[p.page,"第 "+p.page+" 页"]);
    const controls=select("错题范围","range",[["",state.period?"所选周":"整册"],...pages],state.range)+
      (wrong.length?btn("打印错题本","print")+btn("匹配同类练习","practice","","primary"):"");
    const list=wrong.map((f,i)=>`<article class="rp-mistake">
        <div class="rp-row"><b>${i+1}. ${esc(source(f))}</b>${muted(f.q?.type||f.kind)}
          ${muted(f.reviewed?"教师已复核":f.partly_reviewed?"含逐空审核":"系统判错")}${photo(f.photo)}
          ${f.q?.printable?btn("原题加入试卷","add",f.q.id):""}</div>
        <p>${esc(promptFor(f))}</p>
        <div class="rp-answer"><span>作答　<strong>${esc(wrongLiteral(f))}</strong></span>
        <span>参考　<strong>${esc(answerFor(f))}</strong></span></div>
        ${row(tagButtons(f))}
        ${!f.q?muted("未匹配到同版本已审题，保留历史作答，跳过自动选题。"):""}
        <div class="rp-correction">订正与思路</div>
      </article>`).join("");
    const title=label(s)+" · 错题本"+(state.period?" · "+state.period:"")+(state.notebook?" · "+JSON.parse(state.notebook)[1]:"");
    return `<div id="rp-notebook">${panel(title+" · "+wrong.length+" 格",
      muted("仅列已判错格，待核不纳入。练习从本册已审题中匹配相同题型和知识点或素养，排除原题。")+
      (list||empty("所选范围没有已判错格")),row(controls))}</div>`;
  }
  function studentView() {
    const s=data.byId.get(state.student);
    if (!s) return empty("请先在班级管理中添加学生");
    const all=studentFields();
    const options=[["","全部知识点与素养"]];
    for (const [d,title] of Object.entries(dimensions)) {
      const names=M.group(all,d).map(g=>g.name);
      for (const t of names) options.push([aspect(d,t),title+" · "+t]);
    }
    if (state.notebook&&!options.some(([v])=>v===state.notebook)) {
      const [d,t]=JSON.parse(state.notebook);
      options.push([state.notebook,dimensions[d]+" · "+t+"（无记录）"]);
    }
    const controls=row(select("学生","student",data.students.map(st=>[st.id,label(st)]),state.student)+
      select("分析维度","aspect",options,state.notebook)+btn("跳到错题本","jump")+
      (page()?btn("返回第 "+state.page+" 页","page",state.page):""));
    const fields=scoped(all);
    const rows=data.pages.map(p=>{
      const r=p.byId.get(s.id), items=scoped(r.fields);
      return {page:p.page,r,items,left:M.totals(items),right:M.totals(M.baseline(p.fields,items))};
    });
    const base=M.totals(M.baseline(data.fields,fields));
    const selected=page()?.byId.get(s.id);
    const details=selected ? panel("第 "+state.page+" 页 · "+statusText(selected),
      muted(scope(selected))+table(["题号","题面","作答","判定","参考答案","知识点 / 素养"],
        scoped(selected.fields).map(f=>[esc(f.number||f.field_id),esc(promptFor(f)),esc(wrongLiteral(f)),
          ({correct:"对",incorrect:"错",uncertain:"待核"})[f.verdict]+(f.reviewed?" · 已复核":f.partly_reviewed?" · 含逐空审核":""),
          esc(answerFor(f)),row(tagButtons(f))])),resultTools(selected)) : "";
    const personal=Object.entries(dimensions).map(([d,t])=>{
      const groups=M.group(all,d);
      return panel(t+" · 个人与班级",table([t,"本人正确率","同位班级","错 / 待核"],groups.map(g=>[
        btn(g.name,"aspect",aspect(d,g.name),"rp-link"),ratio(g.stats),ratio(M.totals(M.baseline(data.fields,g.items))),
        g.stats.wrong+" / "+g.stats.pending])));
    }).join("");
    const lead=M.group(fields,"knowledge").find(g=>g.stats.wrong);
    const advice=lead ? `优先复习「${lead.name}」，共 ${lead.stats.wrong} 个错格，分布在 ${new Set(lead.wrong.map(f=>f.page)).size} 页。` :
      (fields.length?"可从下方逐页记录核查作答和待核项。":"所选范围暂无个人作答。");
    return panel("个人学情",controls)+
      `<div class="rp-split"><div>${panel("逐页正确率",trend(rows,"本人","本班同作答位"))}</div>
        ${panel("学习建议",`<p>同位班级正确率　${ratio(base)}</p><p>${esc(advice)}</p>`+
          muted("班级值包含本人，仅对照本人已判且版本明确的作答位。已判少时，请结合原图判断。")+
          (lead?row(btn(state.notebook?"查看所选维度错题":"查看这类错题","focusWrong",state.notebook||aspect("knowledge",lead.name),"primary")):""))}</div>`+
      `<div class="rp-page-detail">${details}</div>`+notebook()+`<div class="rp-halves">${personal}</div>`+
      panel("逐页记录",table(["页码","全页状态","所选维度正确率","同位班级","待核率","查看"],rows.reverse().map(x=>[
        btn("第 "+x.page+" 页","detail",x.page,"rp-link"),esc([statusText(x.r),omitted(x.r)].filter(Boolean).join(" · ")),
        ratio(x.left),ratio(x.right),pending(x.left),photo(x.r.photo_url)])));
  }

  function moveTo(selector="#report") {
    const el=root().querySelector(selector)||root();
    el.scrollIntoView({block:"start"});
  }
  function chooseStudent(id) {
    if (state.tab==="page") state.period="";
    state.notebook=state.tab==="topic"?aspect(state.dimension,state.tag):"";
    state.range="";
    state.student=id;
    state.tab="student";
  }
  function goPage(id) {
    state.tab="page";
    state.page=id?Number(id):null;
    state.activeCell=state.filter="";
  }
  function switchContext(classId,workbook) {
    if (paper?.count() && !confirm("切换班级或作业本将清空当前试卷，是否继续？")) return render();
    load(classId,workbook);
  }
  async function exitFull() {
    if (document.fullscreenElement) await document.exitFullscreen();
  }
  document.addEventListener("fullscreenchange",()=>{
    const b=root()?.querySelector('[data-rp="full"]');
    if (b) b.textContent=document.fullscreenElement?"退出全屏":"全屏";
  });
  document.addEventListener("change",e=>{
    if (!e.target.closest("#report")) return;
    const {dataset,value:v}=e.target;
    switch(dataset.rpSelect) {
      case "class": return switchContext(v,null);
      case "workbook": return switchContext(data.class_id,v);
      case "peer": return compare(v);
      case "period":state.period=v;state.range="";state.activeCell="";break;
      case "page": goPage(v); break;
      case "student": state.student=v;break;
      case "aspect": state.notebook=v; break;
      case "range": state.range=v;render();return moveTo("#rp-notebook");
      default:return;
    }
    render();
  });
  document.addEventListener("click",async e=>{
    const b=e.target.closest("#report [data-rp]");
    if (!b) return;
    const {rp:action,v}=b.dataset;
    let target="#report";
    switch(action) {
      case "reload": return load(null,null);
      case "refresh": return load();
      case "full": return document.fullscreenElement?exitFull():root().requestFullscreen?.();
      case "lesson":state.lesson=Number(v);state.reveal=false;break;
      case "reveal":state.reveal=!state.reveal;break;
      case "endLesson":state.lesson=null;await exitFull();break;
      case "photo": await exitFull();return openPreviewModal(v,"作业原图");
      case "scan":case "archive":
        return ReportScan.open(root(),rosterRows,v,action==="archive",{
          class_id:data.class_id,workbook_id:data.workbook_id,page:state.page,label,
          className:classes.find(c=>c.id===data.class_id)?.name,
        });
      case "review":
        await exitFull();
        selectedClassFilter=data.class_id;
        selectedWorkbookFilter=data.workbook_id;
        selectedPageFilter=String(state.page);
        return showTab("exceptions");
      case "correct": return correctPage(v,state.page);
      case "reassign": await exitFull();return openReassignModal(v);
      case "mode": state.mode=state.mode==="grid"?"list":"grid";break;
      case "filter":state.filter=v;break;
      case "tab": state.tab=v;break;
      case "student":chooseStudent(v);break;
      case "page":goPage(v);break;
      case "detail":state.page=Number(v);target=".rp-page-detail";break;
      case "question":state.activeCell=v;target=".rp-question[open]";break;
      case "dimension":state.dimension=v;state.tag="";state.tab="topic";break;
      case "knowledge":case "competencies":
        state.dimension=action;state.tag=v;state.tab="topic";break;
      case "aspect":case "focusWrong":
        state.notebook=v;state.range="";
        if (action==="focusWrong") target="#rp-notebook";
        break;
      case "jump":return moveTo("#rp-notebook");
      case "print":
        await exitFull();
        document.body.classList.add("rp-printing");
        try {window.print();} finally {document.body.classList.remove("rp-printing");}
        return;
      case "repeat":{
        const [sid,name]=JSON.parse(v);
        chooseStudent(sid);
        state.notebook=aspect("knowledge",name);
        target="#rp-notebook";
        break;
      }
      case "bankPage":paper.filter({page:v});state.tab="paper";break;
      case "similar":paper.filter({type:data.bank.find(q=>q.id===v).type});state.tab="paper";break;
      case "bankTag":paper.filter({[state.dimension]:v});state.tab="paper";break;
      case "add":{
        const count=paper.count();
        paper.add(data.bank.find(q=>q.id===v));
        if (count<paper.count()) notify("已加入试卷，共 "+paper.count()+" 题");
        return;
      }
      case "classPractice":{
        const groups=M.group(page().fields,"cell").filter(g=>g.people);
        const wrong=new Map();
        for (const g of groups) {
          const f=g.wrong[0];
          wrong.set(f.q?.id||f.cell,f.q||{prompt:f.prompt});
        }
        paper.recommend([...wrong.values()],`${classes.find(c=>c.id===data.class_id).name} · 第 ${state.page} 页`);
        state.tab="paper";break;
      }
      case "practice":{
        const original=f=>f.q||{prompt:f.prompt};
        const wrong=new Map(mistakes().map(f=>[f.q?.id||f.cell,original(f)]));
        const excluded=whole.fields.filter(f=>f.sid===state.student&&f.verdict==="incorrect").map(original);
        paper.recommend([...wrong.values()],label(data.byId.get(state.student)),6,excluded,
          state.notebook?JSON.parse(state.notebook):null);
        state.tab="paper";break;
      }
      default:return;
    }
    render();
    moveTo(target);
  });
  return {load,reset};
})();
