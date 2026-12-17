// The draft lives only as long as this class / workbook report.
const ReportPaper = (() => {
  "use strict";

  const esc = value => String(value ?? "").replace(/[&<>"']/g,
    c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[c]);
  const normalize = text => String(text ?? "").normalize("NFKC").replace(/\s+/g, "").toLowerCase();
  const face = q => [q.stem, q.prompt].filter(Boolean).join("\n");
  // A changed instruction such as “先算一算” must not make the same
  // calculation a new exercise. Word problems still need their shared stem.
  function faceKey(q) {
    const standalone = q.prompt && ["口算","等式填空","比大小","单位换算"].includes(q.type);
    const text = normalize(standalone ? q.prompt : face(q));
    return text.replace(/^(?:\(\d+\)|\d+、)/, "").replace(/\*/g, "×").replace(/−/g, "-");
  }
  const ready = q => q.printable === true && !!faceKey(q) && !!String(q.answer ?? "").trim();
  const source = q => [`第 ${q.page} 页`, q.title || q.question_id].filter(Boolean).join(" · ");
  const validSize = n => Math.max(1, Math.min(50, Math.floor(Number(n)) || 6));

  function common(a, b, ids, labels) {
    const key = a[ids]?.length && b[ids]?.length ? ids : labels;
    return (a[key] || []).some(id => id && (b[key] || []).includes(id));
  }

  // Prefer the same knowledge point. Within a tier, alternate among the
  // mistakes so a large pool for the first one cannot fill the whole paper.
  function matchQuestions(bank, wrong, size = 6, allWrong = [], focus = null) {
    const limit = validSize(size);
    wrong = wrong.map(q => q || {});
    const excluded = wrong.concat(allWrong).filter(Boolean);
    const originals = new Set(excluded.map(q => q.id).filter(Boolean));
    const used = new Set(excluded.map(faceKey));
    const pool = bank.filter(q => ready(q) && !originals.has(q.id) && !used.has(faceKey(q)) &&
      (!focus || q[focus[0]]?.includes(focus[1])));
    // A whole workbook can repeat the same type and tags hundreds of times.
    // Each distinct tag combination needs only one pass over the bank.
    const cache = new Map();
    const matched = wrong.map(q => {
      const signature = JSON.stringify([q.type, q.knowledge_ids, q.competency_ids, q.knowledge, q.competencies]);
      if (cache.has(signature)) return cache.get(signature);
      const tiers = [[], [], []];
      for (const candidate of pool) {
        if (!q.type || q.type !== candidate.type) continue;
        const kp = common(q, candidate, "knowledge_ids", "knowledge");
        const comp = common(q, candidate, "competency_ids", "competencies");
        if (kp || comp) tiers[kp ? (comp ? 0 : 1) : 2].push(candidate);
      }
      cache.set(signature, tiers);
      return tiers;
    });
    const items = [], reasons = new Map(), origins = new Map();
    const labels = ["同知识点与素养", "同知识点", "同素养"];
    function* candidates(tiers, ranks) {
      for (const tier of ranks) {
        for (const candidate of tiers[tier]) yield [candidate, labels[tier]];
      }
    }
    for (const ranks of [[0, 1], [2]]) {
      const groups = matched.map(t => candidates(t, ranks));
      let previous;
      do {
        previous = items.length;
        for (const [i, group] of groups.entries()) {
          if (items.length === limit) break;
          for (let next = group.next(); !next.done; next = group.next()) {
            const [candidate, label] = next.value;
            const key = faceKey(candidate);
            if (used.has(key)) continue;
            used.add(key);
            items.push(candidate);
            reasons.set(candidate.id, label);
            origins.set(candidate.id, wrong[i]);
            break;
          }
        }
      } while (items.length > previous && items.length < limit);
    }
    const unmatched = matched.filter(t => !t.some(group => group.length)).length;
    return {items, reasons, origins, limit, unmatched};
  }

  const sheetStyle = `
    .ppr-sheet { color:#17232e; background:white; overflow-wrap:anywhere; font:16px/1.7 "KaiTi","STKaiti","Microsoft YaHei",sans-serif }
    .ppr-sheet h2 { font:700 1.3em/1.5 "Microsoft YaHei",sans-serif; margin:0 0 .6em; text-align:center }
    .ppr-sheet .ppr-line { display:flex; gap:1em; break-inside:avoid; page-break-inside:avoid }
    .ppr-sheet .ppr-question { flex:1; min-width:0; white-space:pre-wrap; padding:.55em 0 }
    .ppr-sheet .ppr-head { font-size:.9em; padding-bottom:.6em; margin-bottom:.4em; border-bottom:1px solid #617388 }
    .ppr-sheet .ppr-answer { font-weight:700; margin-top:.35em }
    .ppr-sheet small { display:block; color:#536273; font:12px/1.5 "Microsoft YaHei",sans-serif }
  `;

  function sheet(items, settings, answers) {
    const columns = settings.columns === 2 ? 2 : 1;
    const space = answers ? 0 : [0.5, 2, 4][settings.space];
    let html = `<div class="ppr-sheet"><h2>${esc(settings.title.trim() || "巩固练习")}${answers ? " · 参考答案" : ""}</h2>
      <div class="ppr-head">${answers ? "教师用卷" : "班级 __________　姓名 __________　日期 __________"}　共 ${items.length} 题</div>`;
    for (let i = 0; i < items.length; i += columns) {
      html += '<div class="ppr-line">';
      for (let col = 0; col < columns; col++) {
        const q = items[i + col];
        html += `<div class="ppr-question" style="padding-bottom:${space}em">`;
        if (q) {
          html += `<b>${i + col + 1}.</b> ${esc(face(q))}`;
          if (answers) html += `<div class="ppr-answer">${esc(q.answer)}</div><small>${esc(source(q))}</small>`;
        }
        html += "</div>";
      }
      html += "</div>";
    }
    return html + "</div>";
  }

  // Only the generated sheet enters the print document. No report, roster,
  // student name, recommendation, or answer key is appended to a student copy.
  function printSheet(content, notify) {
    const frame = document.createElement("iframe");
    frame.style.cssText = "position:fixed;left:-2000px;top:0;width:800px;height:1000px;border:0";
    frame.setAttribute("aria-hidden", "true");
    frame.onload = () => {
      const win = frame.contentWindow;
      win.onafterprint = () => frame.remove();
      try {
        win.focus();
        win.print();
      } catch {
        frame.remove();
        notify("无法打开打印窗口，请检查浏览器的打印权限。");
      }
    };
    frame.srcdoc = `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>课堂练习</title>
      <style>@page { size:A4; margin:16mm } body{ margin:0 } ${sheetStyle}</style><body>${content}</body></html>`;
    document.body.append(frame);
  }

  const style = `
    .ppr { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:14px; align-items:start }
    .ppr .rp-panel { margin:0; min-width:0; overflow-wrap:anywhere }
    .ppr .ppr-spread { justify-content:space-between }
    .ppr .ppr-fields { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin:12px 0 }
    .ppr .ppr-fields > * { min-width:0; width:100% }
    .ppr .ppr-wide { grid-column:1 / -1 }
    .ppr .ppr-item { border-top:1px solid #e4eaf0; padding:12px 0; line-height:1.55; font-size:14px }
    .ppr .ppr-item button { flex-shrink:0 }
    .ppr .ppr-item details { margin-top:4px; color:#526374 }
    .ppr .ppr-item summary { cursor:pointer; font-size:13px }
    .ppr .ppr-kp { color:#1d628b; margin:4px 0; font-size:12px }
    .ppr .ppr-text { white-space:pre-wrap; margin-top:4px }
    .ppr .ppr-scroll { max-height:65vh; overflow:auto; padding-right:6px; margin:10px 0; scrollbar-width:thin }
    .ppr .ppr-scroll:empty { margin:0 }
    .ppr .ppr-empty { padding:32px 14px; text-align:center; color:#596e82; background:#f6f8fb; border-radius:8px }
    .ppr .ppr-preview { padding:16px; border:1px solid #d6e0ea; margin-top:12px }
    .ppr .ppr-preview .ppr-sheet { font-size:14px }
    .ppr .ppr-note { background:#edf6ff; padding:12px; border-radius:8px; font-size:13px; line-height:1.8; margin-bottom:10px }
    .ppr .ppr-warn { color:#92490c }
    .ppr .ppr-controls { display:flex; gap:6px; align-items:center; flex-wrap:wrap; margin-top:10px }
    .ppr .ppr-controls input { min-width:0; width:100% }
    .ppr .ppr-note input[type=number] { width:72px }
    .ppr .ppr-actions { display:flex; gap:4px }
    .ppr .ppr-actions button { padding:4px 8px }
    @media(max-width:900px) { .ppr { grid-template-columns:minmax(0,1fr) } }
    @media(max-width:520px) { .ppr .ppr-fields { grid-template-columns:minmax(0,1fr) } }
  `;

  function create(bank, notify = () => {}, onCountChange = () => {}) {
    const pageSize = 8;
    const options = (list, value, prefix = "") => list.map(item =>
      `<option value="${esc(item)}"${String(item) === String(value) ? " selected" : ""}>${esc(prefix + item)}</option>`
    ).join("");
    const button = (action, label, disabled = false, primary = false, id = "") =>
      `<button type="button" data-ppr="${action}" data-ppr-id="${esc(id)}" class="${primary ? "primary" : ""}"${disabled ? " disabled" : ""}>${label}</button>`;
    const blank = () => ({type:"", knowledge:"", competencies:"", page:"", keyword:"", onlyReady:false});
    const defaults = () => ({title:"巩固练习", columns:1, space:1});
    const lookup = new Map(bank.map(q => [q.id, q]));
    let filters = blank(), settings = defaults(), page = 0, selected = [];
    let recommendation = null, saved = null, root, mode = "edit";
    const find = selector => root.querySelector(selector);
    const changed = () => onCountChange(selected.length);
    const selectedKeys = () => new Set(selected.map(faceKey));

    function filter(values = {}) {
      filters = {...blank(), ...values};
      page = 0;
    }

    function add(question) {
      const q = lookup.get(question?.id);
      if (!q || !ready(q)) return notify(q?.reason || "题面或答案不完整，暂不能加入试卷。");
      if (selectedKeys().has(faceKey(q))) return notify("相同题面已在卷中。");
      selected.push(q);
      mode = "edit";
      changed();
    }

    function recommend(wrong, label, size = 6, allWrong = [], focus = null) {
      if (!recommendation) saved = {selected, settings, filters, page};
      // Historical text helps exclude duplicates. Only a versioned bank item
      // can supply the type and tags for a new recommendation.
      const sources = wrong.map(q => {
        const current = lookup.get(q?.id);
        if (current && current.answer_key_sha256 === q.answer_key_sha256) return current;
        return {id:q?.id, prompt:q?.prompt, stem:q?.stem};
      });
      recommendation = {...matchQuestions(bank, sources, size, allWrong, focus), wrong, label, allWrong, focus};
      selected = recommendation.items.slice();
      settings = {...defaults(), title:"专项巩固练习"};
      mode = "edit";
      filter({onlyReady:true, ...(focus ? {[focus[0]]:focus[1]} : {})});
      changed();
    }

    function filtered() {
      const word = normalize(filters.keyword);
      return bank.filter(q =>
        (!filters.type || q.type === filters.type) &&
        (!filters.page || String(q.page) === filters.page) &&
        (!filters.knowledge || q.knowledge.includes(filters.knowledge)) &&
        (!filters.competencies || q.competencies.includes(filters.competencies)) &&
        (!filters.onlyReady || ready(q)) &&
        (!word || normalize([q.title, face(q), q.type, ...q.knowledge, ...q.competencies].join(" ")).includes(word)));
    }

    function renderList() {
      const rows = filtered(), keys = selectedKeys();
      const pages = Math.ceil(rows.length / pageSize);
      const shown = rows.slice(page * pageSize, (page + 1) * pageSize);
      const ids = new Set(selected.map(q => q.id));
      const canAdd = shown.some(q => ready(q) && !keys.has(faceKey(q)));
      find(".ppr-count").innerHTML = `<span>符合 ${rows.length} 题 · 可用 ${rows.filter(ready).length} 题</span>
        ${button("all", "选入本页可用题", !canAdd)}`;
      find(".ppr-catalog").innerHTML = shown.map(q => {
        const included = keys.has(faceKey(q));
        return `<div class="ppr-item">
          <div class="rp-row ppr-spread"><span class="rp-muted">${esc(q.type)} · ${esc(source(q))}</span>
            ${ids.has(q.id) ? button("remove", "移出试卷", false, false, q.id) :
              button("add", included ? "已选同题" : "加入试卷", included || !ready(q), false, q.id)}</div>
          <div class="ppr-text">${esc(face(q) || "缺少文字题面")}</div>
          <div class="ppr-kp">${esc([...q.knowledge, ...q.competencies].join(" · "))}</div>
          ${!ready(q) ? `<div class="ppr-warn">${esc(q.reason || "题面或答案不完整")}，仅供查阅</div>` : ""}
          ${/^\/api\/answer-keys\/figures\/[a-f0-9]{64}\.jpg$/.test(q.figure_url) ?
            `<details><summary>查看配图</summary><img loading="lazy" style="max-width:100%" alt="原题配图" src="${esc(q.figure_url)}"></details>` : ""}
          <details><summary>参考答案与来源</summary>${esc(q.answer || "未提供")}<br>作答位 ${esc(q.field_ids.join("、"))}</details>
        </div>`;
      }).join("") || `<div class="ppr-empty">${bank.length ? "没有符合条件的题，请调整筛选。" : "本册还没有教师已审题目。"}</div>`;
      find(".ppr-pages").innerHTML = pages > 1 ?
        `${button("prev", "上一页", !page)} 第 ${page + 1} / ${pages} 页 ${button("next", "下一页", page + 1 === pages)}` : "";
    }

    function note() {
      const r = recommendation;
      if (!r) return "";
      const n = r.items.length;
      return `<div class="ppr-note">
        <b>${esc(r.label)} · 按 ${r.wrong.length} 道错题推荐 ${n} / ${r.limit} 题</b>
        ${r.focus ? `<div>限选${r.focus[0] === "knowledge" ? "知识点" : "素养"}「${esc(r.focus[1])}」</div>` : ""}
        <div>限定同题型，优先同知识点，其次同素养。已跳过原题、重复题面和不可组卷题。</div>
        ${n < r.limit ? `<div class="ppr-warn">匹配不足，还差 ${r.limit - n} 题，可从题库手动补充。</div>` : ""}
        ${r.unmatched ? `<div class="ppr-warn">${r.unmatched} 道错题缺少同版本题面、标签，或没有可用的同类题。</div>` : ""}
        <div class="rp-row">
          <label>目标 <input type="number" min="1" max="50" step="1" required value="${r.limit}" data-ppr-size> 题</label>
          ${button("again", "按数量重选")}${button("restore", "返回原试卷")}
        </div></div>`;
    }

    function renderPreview() {
      const panel = find(".ppr-current");
      if (!selected.length) {
        panel.innerHTML = '<div class="ppr-empty">从题库选题后，可在这里调整顺序并预览卷面。</div>';
      } else if (mode === "edit") {
        panel.innerHTML = selected.map((q, i) => `<div class="ppr-item">
          <div class="rp-row ppr-spread">
            <span class="rp-muted">${i + 1}. ${esc(q.type)} · ${esc(source(q))}</span>
            <span class="ppr-actions">${button("up", "上移", !i, false, q.id)}
              ${button("down", "下移", i === selected.length - 1, false, q.id)}
              ${button("remove", "移除", false, false, q.id)}</span>
          </div>
          <div class="ppr-text">${esc(face(q))}</div>
          <div class="ppr-kp">${esc([recommendation?.reasons.get(q.id), ...q.knowledge, ...q.competencies].filter(Boolean).join(" · "))}</div>
          ${recommendation?.origins.has(q.id) ? `<details><summary>对应错题 · ${esc(source(recommendation.origins.get(q.id)))}</summary>
            ${esc(face(recommendation.origins.get(q.id)))}</details>` : ""}
        </div>`).join("");
      } else {
        panel.innerHTML = `<div class="ppr-preview">${sheet(selected, settings, mode === "answers")}</div>`;
      }
    }

    function renderDraft() {
      const empty = !selected.length;
      find(".ppr-total").innerHTML = `<strong>当前试卷 · ${selected.length} 题</strong>${button("clear", "清空选题", empty)}`;
      find(".ppr-modes").innerHTML = [["edit","调整顺序"],["student","学生卷"],["answers","参考答案"]].map(
        ([k, name]) => button(k, name, empty, mode === k)).join("");
      find(".ppr-print").innerHTML = button("print", "打印学生卷", empty, true) + button("key", "打印参考答案", empty);
      renderPreview();
    }

    function click(e) {
      const btn = e.target.closest("button[data-ppr]");
      if (!btn || btn.disabled) return;
      const action = btn.dataset.ppr, id = btn.dataset.pprId;
      const index = selected.findIndex(q => q.id === id);
      switch (action) {
        case "reset": filter(); return render(root);
        case "prev": case "next":
          page += action === "next" ? 1 : -1;
          find(".ppr-catalog").scrollTop = 0;
          return renderList();
        case "add": add(lookup.get(id)); break;
        case "all": {
          const keys = selectedKeys();
          for (const q of filtered().slice(page * pageSize, (page + 1) * pageSize)) {
            if (!ready(q) || keys.has(faceKey(q))) continue;
            selected.push(q);
            keys.add(faceKey(q));
          }
          mode = "edit";
          changed();
          break;
        }
        case "up": case "down": {
          const dest = index + (action === "up" ? -1 : 1);
          if (index < 0 || !selected[dest]) return;
          [selected[index], selected[dest]] = [selected[dest], selected[index]];
          return renderPreview();
        }
        case "remove":
          if (index < 0) return;
          selected.splice(index, 1);
          changed();
          break;
        case "clear":
          if (!window.confirm("清空当前试卷中的全部选题？")) return;
          selected = [];
          mode = "edit";
          changed();
          break;
        case "student": case "answers": case "edit":
          mode = action;
          find(".ppr-current").scrollTop = 0;
          return renderDraft();
        case "print": case "key":
          if (!selected.length) return;
          return printSheet(sheet(selected, settings, action === "key"), notify);
        case "again": {
          const size = find("[data-ppr-size]");
          if (!size.reportValidity()) return;
          if (selected.length && !window.confirm("重新匹配会替换当前选题，是否继续？")) return;
          const oldSettings = settings;
          recommend(recommendation.wrong, recommendation.label, size.value, recommendation.allWrong, recommendation.focus);
          settings = oldSettings;
          return render(root);
        }
        case "restore":
          if (selected.length && !window.confirm("退出推荐练习并恢复之前的试卷？")) return;
          selected = saved.selected;
          settings = saved.settings;
          filters = saved.filters;
          page = saved.page;
          recommendation = saved = null;
          mode = "edit";
          changed();
          return render(root);
        default: return;
      }
      renderList();
      renderDraft();
    }

    function render(container) {
      root = container;
      const dropdown = (key, label, values) => `<select data-ppr-filter="${key}" aria-label="${label}">
        <option value="">全部${label}</option>${options(values, filters[key], key === "page" ? "P" : "")}</select>`;
      const values = key => Array.from(new Set(
        bank.flatMap(q => q[key]).concat(filters[key]).filter(Boolean).map(String)
      )).sort((a,b) => String(a).localeCompare(String(b), "zh", {numeric:true}));
      root.innerHTML = `<style>${style}${sheetStyle}</style><div class="ppr">
        <div class="rp-panel">
          <div class="rp-row ppr-spread"><strong>已审题库 · ${bank.length} 题</strong>${button("reset", "重置筛选")}</div>
          <div class="ppr-fields">
            <input type="search" class="ppr-wide" aria-label="搜索题库" data-ppr-filter="keyword"
              value="${esc(filters.keyword)}" placeholder="搜索题干、题型或标签">
            ${dropdown("type", "题型", values("type"))}${dropdown("page", "页码", values("page"))}
            ${dropdown("knowledge", "知识点", values("knowledge"))}${dropdown("competencies", "核心素养", values("competencies"))}
            <label class="ppr-wide"><input type="checkbox" data-ppr-filter="onlyReady"${filters.onlyReady ? " checked" : ""}> 只看可组卷题</label>
          </div>
          <div class="rp-row ppr-spread ppr-count rp-muted" aria-live="polite"></div>
          <div class="ppr-scroll ppr-catalog"></div>
          <div class="rp-row ppr-pages"></div>
        </div>
        <div class="rp-panel">
          ${note()}
          <div class="rp-row ppr-spread ppr-total"></div>
          <div class="ppr-controls">
            <input aria-label="试卷标题" data-ppr-setting="title" maxlength="50" value="${esc(settings.title)}">
            <select aria-label="每行题数" data-ppr-setting="columns">
              <option value="1">单栏</option><option value="2"${settings.columns === 2 ? " selected" : ""}>双栏</option>
            </select>
            <select aria-label="作答留白" data-ppr-setting="space">
              ${["紧凑","标准","加大"].map((text,i) => `<option value="${i}"${settings.space === i ? " selected" : ""}>${text}留白</option>`).join("")}
            </select>
            <div class="rp-row ppr-print"></div>
          </div>
          <div class="rp-muted" style="margin:8px 0">学生卷和答案分开打印。请先核对题面与留白，分页以 A4 打印预览为准。</div>
          <div class="rp-row ppr-modes"></div>
          <div class="ppr-scroll ppr-current"></div>
        </div>
      </div>`;
      const builder = find(".ppr");
      builder.onclick = click;
      builder.oninput = e => {
        const el = e.target;
        const {pprFilter, pprSetting} = el.dataset;
        if (pprFilter) {
          filters[pprFilter] = el.type === "checkbox" ? el.checked : el.value;
          page = 0;
          find(".ppr-catalog").scrollTop = 0;
          renderList();
        }
        if (pprSetting) {
          settings[pprSetting] = pprSetting === "title" ? el.value : Number(el.value);
          if (mode !== "edit") renderPreview();
        }
      };
      renderList();
      renderDraft();
    }

    return {render, recommend, filter, add, count: () => selected.length};
  }

  return {create, matchQuestions, sheet};
})();

if (typeof module !== "undefined" && module.exports) module.exports = ReportPaper;
