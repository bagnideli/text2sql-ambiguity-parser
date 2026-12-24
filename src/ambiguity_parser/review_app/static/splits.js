/** Состав и предпросмотр выборок. Решения о группах принимает сервер. */
const labels = {
  train: "Train", validation: "Validation", test: "Test",
  development: "Development", unassigned: "Без выборки"
};
const tabs = Object.keys(labels);
const metrics = {
  clear: "Однозначные", context: "Есть контекст", repeated_schema: "Повторная схема"
};
const categories = {
  batch: "Партии", source: "Источники", findings: "Число находок",
  effect: "Влияние контекста", query: "Длина запроса", ddl: "Размер DDL"
};
const percent = (n, total) => total ? (100*n/total).toLocaleString("ru", {maximumFractionDigits:1})+" %" : "—";

/** Показать результат проверки. Сохранение доступно только после предпросмотра. */
export async function showSplits({app, api, esc, heading, notify, state, load, render}) {
  app.innerHTML = '<div id="split-view"><p class="loading">Сверяем семейства и связи…</p></div>';
  const host = app.firstElementChild;
  let data;
  let selected = "train";
  let page = 0;
  let search = "";
  let reviewer = "all";
  const pageSize = 20;
  const part = () => data.after || data.current;
  const plan = () => data.proposed || data.plan;

  /** Для долей используем число принятых записей в конкретной части. */
  function table(keys) {
    const parts = part().parts;
    const columns = ["train","validation","test","total"];
    return `<div class="split-scroll"><table><thead><tr><th>Показатель</th>${columns.map(key =>
      `<th>${labels[key] || "Весь корпус"}</th>`).join("")}</tr></thead><tbody>
      ${keys.map(key => {
        const [kind, value] = key.split("/");
        const title = metrics[key] || (kind === "class" ? state.labels.types[value] : value);
        return `<tr><td>${esc(title)}</td>${columns.map(column => {
          const count = parts[column][key] || 0;
          const total = parts[column].records;
          return `<td>${count} <small>${percent(count,total)}</small>
            <meter min="0" max="${total || 1}" value="${count}" aria-label="${esc(title)}"></meter></td>`;
        }).join("")}</tr>`;
      }).join("")}</tbody></table></div>`;
  }

  function records() {
    const assignment = plan().assignments;
    const rows = state.latest.filter(r => {
      const split = assignment[r.family_id] || "unassigned";
      const included = selected === "development" ? ["train","validation"].includes(split) : selected === split;
      return included && r.metadata.status === "approved" &&
        (reviewer === "all" || r.metadata.reviews.at(-1)?.reviewer_type === reviewer) &&
        `${r.record_id} ${r.family_id} ${r.input.query}`.toLowerCase().includes(search.toLowerCase());
    });
    const first = page*pageSize;
    const visible = rows.slice(first,first+pageSize);
    const count = host.querySelector("#split-count");
    count.textContent = rows.length ? `${first+1}–${first+visible.length} из ${rows.length}` : "Нет записей";
    host.querySelector("#split-list").innerHTML = visible.map(r => `<div class="list-row">
      <a href="#record/${r.record_id}">№${r.record_id} · ${esc(r.input.query)}</a>
      <a class="tag" href="#family/${r.family_id}">Семейство ${r.family_id}</a></div>`).join("");
    host.querySelector("#split-prev").disabled = page === 0;
    host.querySelector("#split-next").disabled = first+pageSize >= rows.length;
    const link = host.querySelector("#split-download");
    link.hidden = selected === "unassigned" || !!data.after || !!data.unassigned.length;
    link.href = `/api/splits/export?selection=${selected}&reviewer=${reviewer}`;
    link.textContent = `Скачать ${labels[selected]} · JSONL`;
  }

  function draw() {
    const {parts, overlap} = part();
    const planned = !!data.after;
    const actions = planned ?
      '<button data-split="cancel">Отмена</button><button class="primary" data-split="apply">Сохранить распределение</button>' :
      `<button data-action="refresh">Обновить</button>${data.unassigned.length ?
        '<button class="primary" data-split="preview">Предпросмотр распределения</button>' : ""}`;
    const cards = tabs.slice(0,4).map(key => {
      const row = parts[key];
      const before = data.current.parts[key].records;
      return `<div class="stat"><span>${labels[key]} · ${percent(row.records,parts.total.records)}</span>
        <strong>${planned ? before+" → " : ""}${row.records}</strong>
        <small>Семейств ${row.families} · DDL ${row.schemas}</small></div>`;
    }).join("");
    const pending = state.latest.filter(r => !["approved","rejected"].includes(r.metadata.status)).length;
    const allKeys = Object.keys(parts.total);
    const breakdown = Object.entries(categories).map(([prefix,title]) =>
      `<details><summary>${title}</summary>${table(allKeys.filter(k=>k.startsWith(prefix+"/")))}</details>`).join("");
    host.innerHTML = heading(planned ? "Предпросмотр выборок" : "Выборки",
      `Принято ${parts.total.records} · Целевые доли ${plan().ratios.join(" : ")} · Seed ${plan().seed}`,actions) +
      `${planned ? '<div class="banner warning">Изменения ещё не сохранены. Сравните состав и баланс перед подтверждением.</div>' : ""}
      <div class="stats split-cards">${cards}</div>
      <div class="banner">Связи проверены · Групп ${data.groups} · Общих DDL у Development и Test ${overlap}.
        Development объединяет Train и Validation. Test отложен для итоговой оценки.</div>
      ${pending ? `<div class="banner warning">До распределения завершите ревью. Осталось записей — ${pending}.</div>` : ""}
      ${data.unassigned.length ? `<section class="panel"><h2>${planned ? "Новые назначения" : "Семейства без выборки"} · ${data.unassigned.length}</h2>
        ${data.unassigned.map(id => `<a class="tag" href="#family/${id}">№${id} ${labels[plan().assignments[id]] || ""}</a>`).join("")}</section>` : ""}
      <section class="panel"><h2>Баланс выборок</h2>
        <p class="hint">Количество и доля записей внутри каждой выборки. В одном запросе могут встречаться несколько классов и источников. Длина измеряется в символах.</p>
        ${table(["clear","context",...allKeys.filter(k=>k.startsWith("class/"))])}
        ${breakdown}
      </section>
      <section class="panel"><h2>Состав и экспорт</h2>
        <div class="three"><label>Выборка<select id="split-part">${tabs.map(k=>`<option value="${k}">${labels[k]}</option>`).join("")}</select></label>
        <label>Последнее принятие<select id="split-reviewer"><option value="all">Все</option><option value="human">Человек</option><option value="llm">LLM</option></select></label>
        <label>Поиск в списке<input id="split-search" type="search" placeholder="Запрос, номер записи или семьи"></label></div>
        <p class="hint">Экспорт учитывает выборку и автора ревью. Поиск ограничивает только список на экране.
        ${data.unassigned.length ? "Экспорт станет доступен после сохранения распределения." : ""}</p>
        <div class="actions"><button id="split-prev" data-split="prev">Назад</button>
        <span id="split-count" class="compact"></span><button id="split-next" data-split="next">Далее</button>
        <a id="split-download" class="button" download></a></div><div id="split-list"></div></section>`;
    host.querySelector("#split-part").value = selected;
    host.querySelector("#split-reviewer").value = reviewer;
    host.querySelector("#split-search").value = search;
    records();
  }

  async function fetchPlan(preview) {
    const result = await api(preview ? "splits?preview=true" : "splits");
    if (result.corpus_token !== state.token) {
      await load();
      if (host.isConnected) await render();
      return;
    }
    data = result;
    if (data.unassigned.length) selected = preview ? "train" : "unassigned";
    page = 0;
    draw();
  }

  host.addEventListener("input", () => {
    selected = host.querySelector("#split-part").value;
    reviewer = host.querySelector("#split-reviewer").value;
    search = host.querySelector("#split-search").value;
    page = 0;
    records();
  });
  host.addEventListener("click", async event => {
    const button = event.target.closest("[data-split]");
    if (!button) return;
    const command = button.dataset.split;
    if (command === "next" || command === "prev") {
      page += command === "next" ? 1 : -1;
      records();
      return;
    }
    const controls = host.querySelectorAll("[data-split]");
    controls.forEach(b => b.disabled = true);
    try {
      if (command === "apply") {
        await api("splits",{confirmation:data.confirmation});
        notify("Распределение сохранено");
      }
      await fetchPlan(command === "preview");
    } catch (error) {
      notify(error.message,true);
      controls.forEach(b => b.disabled = false);
      records();
    }
  });
  try { await fetchPlan(false); }
  catch (error) {
    host.innerHTML = heading("Выборки","Проверка разбиения не пройдена",'<button data-action="refresh">Повторить</button>') +
      `<div class="banner error">${esc(error.message)}</div>`;
  }
}
