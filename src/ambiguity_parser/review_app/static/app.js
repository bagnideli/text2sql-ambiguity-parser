/**
 * Экраны и действия локального приложения ревью.
 *
 * state хранит текущее представление корпуса от сервера. Формы меняют рабочую
 * копию записи в браузере. Команды сохранения передают данные и отпечаток
 * состояния серверу, который проверяет и записывает их.
 */
import {showSplits} from "./splits.js";
import {selectionOffsets, slicePoints} from "./quotes.js";
import {identityChoices, canonicalIdentity, uniqueIdentityMatch} from "./identities.js";

const app = document.querySelector("#app");
const defaultTitle = document.title;
const csrf = document.querySelector('meta[name="corpus-token"]').content;
const clone = value => structuredClone(value);
// Текст корпуса экранируется перед включением в HTML, а не интерпретируется как разметка.
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const externalLink = url => /^https?:\/\//i.test(url) ? `<a href="${esc(url)}" target="_blank" rel="noreferrer noopener">${esc(url)}</a>` : esc(url);
const pretty = value => JSON.stringify(value, null, 2);
const $ = id => document.getElementById(id);
const val = id => $(id)?.value ?? "";
const statusBadge = status => `<span class="badge ${esc(status)}">${esc(state.labels.statuses[status])}</span>`;
const field = (label, id, value = "", type = "text") => `<label>${esc(label)}<input id="${id}" type="${type}" value="${esc(value)}"></label>`;
const area = (label, id, value = "", cls = "", rows = 3) => `<label>${esc(label)}<textarea id="${id}" class="${cls}" rows="${rows}">${esc(value)}</textarea></label>`;
const options = (entries, selected, blank = false) => (blank ? '<option value="">Все</option>' : "") + entries.map(([key,label]) => `<option value="${esc(key)}" ${String(key) === String(selected) ? "selected" : ""}>${esc(label)}</option>`).join("");
const select = (label, id, entries, selected) => `<label>${esc(label)}<select id="${id}">${options(entries, selected)}</select></label>`;
const heading = (title, description, actions = "") => `<div class="page-heading"><div><div class="eyebrow">Рабочая среда корпуса</div><h1>${esc(title)}</h1><p class="muted">${esc(description)}</p></div><div class="actions">${actions}</div></div>`;
const empty = (title, text, actions = "") => `<div class="empty"><div class="eyebrow">Начало работы</div><h2>${esc(title)}</h2><p class="muted">${esc(text)}</p><div class="actions" id="empty-actions">${actions}</div></div>`;
const diagnosticsHTML = items => items.length ? items.map(d => `<div class="diagnostic ${esc(d.severity)}"><strong>${esc(d.message)}</strong><small>${esc(d.code)} · ${esc(d.path)}</small></div>`).join("") : '<div class="banner">Технические ошибки не найдены. Смысловую правильность разметки проверяет ревьюер.</div>';

// state — полученное состояние сервера; editor — рабочая копия открытой записи.
// baseline сохраняет исходную редакцию для сравнения и не изменяется вместе с формой.
let state;
let editor = null;
let baseline = null;
let dirty = false;
let selectedSpan = null;
let activeFinding = null;
let queryNeedsCheck = false;
let preparationTouched = false;
let importPreview = null;
let importToken = null;
let registryKind = "schemas";
let filters = {search:"", status:"", type:"", family:"", source:"", domain:""};
let previousHash = location.hash || "#queue";
let identity;
try { identity = JSON.parse(localStorage.getItem("corpus-reviewer") || "null"); } catch { identity = null; }
let rememberedIdentities;
try { rememberedIdentities = JSON.parse(localStorage.getItem("corpus-reviewer-options") || "[]"); } catch { rememberedIdentities = []; }

/** Показать сообщение в полосе уведомлений. Для ошибки время показа больше. */
function notify(message, error = false) {
  const notice = $("notice");
  notice.textContent = message;
  notice.className = error ? "error" : "";
  notice.hidden = false;
  clearTimeout(notify.timeout);
  notify.timeout = setTimeout(() => { notice.hidden = true; }, error ? 12000 : 4500);
}

/**
 * Обратиться к JSON-маршруту /api/path.
 *
 * Без body отправляет GET. При переданном body отправляет POST с JSON и токеном
 * текущей страницы. Возвращает разобранный JSON. Ошибка HTTP или некорректный
 * JSON отклоняет Promise, а доступная диагностика выводится в открытой панели.
 */
async function api(path, body) {
  const response = await fetch(`/api/${path}`, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type":"application/json", "X-Corpus-Token":csrf}, body: JSON.stringify(body)
  });
  let data;
  try { data = await response.json(); }
  catch { throw new Error(`Сервер вернул неожиданный ответ (${response.status}). Проверьте терминал приложения.`); }
  if (!response.ok) {
    const panel = $("record-diagnostics") || $("registry-diagnostics") || $("import-results");
    if (data.diagnostics && panel) panel.innerHTML = diagnosticsHTML(data.diagnostics);
    const diagnostic = data.diagnostics?.find(d=>d.severity === "error");
    throw new Error(diagnostic?.message || data.message || data.detail || `Ошибка ${response.status}`);
  }
  return data;
}

/** Загрузить снимок /api/state и заменить локальное состояние state. */
async function load() { state = await api("state"); }
/** Отметить несохранённые правки и обновить индикатор формы, если он открыт. */
function markDirty() { dirty = true; if ($("save-indicator")) $("save-indicator").textContent = "Есть несохранённые изменения"; }
/**
 * Вернуть выбранного автора или проверяющего для команды записи.
 *
 * Если имя ещё не задано, открывает диалог выбора и прерывает текущую команду.
 */
function currentIdentity() {
  if (!identity?.reviewer?.trim()) {
    openIdentityDialog();
    throw new Error("Сначала укажите автора и проверяющего.");
  }
  return identity;
}
function updateIdentityLabel() { $("identity-button").textContent = identity?.reviewer || "Указать проверяющего"; }
// localStorage хранит предпочтения проверяющего, но не является хранилищем записей корпуса.
function knownIdentities() { return identityChoices(state?.corpus, rememberedIdentities, identity); }
/** Обновить подсказки имён для выбранного типа проверяющего. */
function updateIdentityOptions() {
  $("reviewer-options").replaceChildren(...knownIdentities().filter(item=>item.reviewer_type === val("reviewer-type")).map(item=>{
    const option=document.createElement("option");
    option.value=item.reviewer;
    option.label=item.reviewer_type === "human" ? "Человек" : "LLM";
    return option;
  }));
}
/** Открыть диалог с текущим именем и типом или исходными значениями. */
function openIdentityDialog() {
  $("reviewer-name").value=identity?.reviewer || "";
  $("reviewer-name").setCustomValidity("");
  $("reviewer-type").value=identity?.reviewer_type || "human";
  updateIdentityOptions();
  $("identity-dialog").showModal();
}

/**
 * Вернуть последние редакции, соответствующие фильтрам очереди.
 *
 * Класс проверяется по находкам текущей редакции. Для источника учитываются
 * ссылки её семейства. Поиск использует ID, запрос и заметку варианта.
 */
function filteredRecords() {
  return state.latest.filter(r => {
    const family = state.corpus.families.find(f => f.family_id === r.family_id);
    return (!filters.search || `${r.record_id} ${r.input.query} ${r.metadata.variant_note}`.toLowerCase().includes(filters.search.toLowerCase()))
      && (!filters.status || r.metadata.status === filters.status)
      && (!filters.type || (r.target || []).some(f => f.type === filters.type))
      && (!filters.family || String(r.family_id) === filters.family)
      && (!filters.domain || r.metadata.domain === filters.domain)
      && (!filters.source || (family?.references || []).some(ref => ref.source_id === filters.source));
  });
}

/** Название вкладки следует открытому экрану; очередь сохраняет исходное название. */
function setPageTitle(section = "") {
  document.title = section ? `Корпус - ${section}` : defaultTitle;
}

/** Построить очередь по текущему state с фильтрами и счётчиками записей. */
function queue() {
  setPageTitle();
  app.innerHTML = heading("Очередь работы", "Подготовка, разметка и ревью — с сохранением редакций и истории ревью.",
    '<button data-action="refresh">Обновить</button><a class="button primary" href="#record/new">Новая запись</a>')
    + `<div class="stats">${[["Текущих записей",state.stats.records],["Ожидают ревью",state.stats.statuses.ready_for_review || 0],["Принято",state.stats.statuses.approved || 0],["Семейств",state.stats.families]].map(([label,n]) => `<div class="stat"><span>${label}</span><strong>${n}</strong></div>`).join("")}</div>`
    + (!state.initialized ? empty("Корпус ещё не создан", "Инициализация создаст пустые файлы корпуса. Правила уже находятся в docs/annotation_rules/. Исходные датасеты и учебные примеры автоматически не загружаются.", '<button class="primary" data-action="initialize">Создать пустой корпус</button>') : `
    <div class="toolbar">
      ${field("Поиск по запросу или ID", "filter-search", filters.search)}
      <label>Статус<select id="filter-status">${options(Object.entries(state.labels.statuses),filters.status,true)}</select></label>
      <label>Класс<select id="filter-type">${options(Object.entries(state.labels.types),filters.type,true)}</select></label>
      <label>Семейство<select id="filter-family">${options(state.corpus.families.map(f=>[f.family_id,`№ ${f.family_id}`]),filters.family,true)}</select></label>
    </div>
    <details><summary>Дополнительные фильтры</summary><div class="toolbar">
      <label>Источник<select id="filter-source">${options(state.corpus.sources.sources.map(s=>[s.source_id,s.name]),filters.source,true)}</select></label>
      <label>Область<select id="filter-domain">${options([...new Set(state.latest.map(r=>r.metadata.domain))].sort().map(d=>[d,d]),filters.domain,true)}</select></label>
      <button data-action="reset-filters">Сбросить фильтры</button></div></details>
    <div id="queue-results"></div>`);
  if (state.initialized) renderQueueRows();
}

/** Перерисовать результаты очереди по текущим фильтрам без перезагрузки формы. */
function renderQueueRows() {
  const rows = filteredRecords();
  $("queue-results").innerHTML = `<p class="filter-summary">Показано ${rows.length} из ${state.latest.length} · только последние редакции</p>`
    + (rows.length ? `<div class="table-wrap"><table><thead><tr><th>Запись</th><th>Запрос</th><th>Разметка</th><th>Статус</th></tr></thead><tbody>${rows.map(r => `<tr><td><a href="#record/${r.record_id}">№ ${r.record_id}</a><small>ред. ${r.revision} · семья ${r.family_id}</small>${previousApprovalLink(r.record_id)}</td><td><a class="query-link" href="#record/${r.record_id}">${esc(r.input.query || "Запрос пока не заполнен")}</a><small>${esc(r.metadata.domain)}${r.metadata.variant_note ? " · " + esc(r.metadata.variant_note) : ""}</small></td><td>${r.target === null ? '<span class="muted">Не завершена</span>' : r.target.length ? `${r.target.length} находок<br>${[...new Set(r.target.map(f=>f.type))].map(t=>`<span class="tag">${esc(state.labels.types[t])}</span>`).join("")}` : '<span class="muted">Без целевых проблем · []</span>'}</td><td>${statusBadge(r.metadata.status)}</td></tr>`).join("")}</tbody></table></div>`
    : empty("Здесь пока нет записей", state.latest.length ? "Измените фильтры, чтобы увидеть другие записи." : "Сначала добавьте семейство и описание схемы, затем создайте запись или импортируйте подготовленную партию.", '<a class="button" href="#registries">Открыть реестры</a>'));
}

/** Вернуть описание БД из текущего реестра или undefined, если id не найден. */
function schemaById(id) {
  return state.corpus.schemas.find(schema=>schema.schema_id === id);
}

/** Вернуть ID схемы текущей или исторической редакции. */
function recordSchemaId(input) {
  return input.schema_id ?? input.context.schema_id;
}

/** Показать ссылку на редакцию, принятую до перехода на единый контекст. */
function previousApprovalLink(recordId) {
  const revision = state.approvals_before_context_migration[recordId];
  return revision ? `<small><a href="#record/${recordId}/${revision}">Принято до переноса · ред. ${revision}</a></small>` : "";
}

/** Вернуть подпись схемы с форматом и ID заменившей схемы при наличии. */
function schemaSummary(schema) {
  if (!schema) return "Схема не найдена";
  const format = "ddl" in schema ? "DDL" : "Архивное описание";
  return schema.superseded_by ? `Заменена на ${schema.superseded_by} · ${format}` : format;
}

function schemaCaption(id) {
  return `<p class="compact">Схема БД · ${esc(id)} · ${esc(schemaSummary(schemaById(id)))}</p>`;
}

/** Обновить видимый текст схемы, выбранной в форме записи. */
function refreshSchemaPreview() {
  const schema = schemaById(val("schema-id"));
  $("schema-details").textContent = schemaSummary(schema);
  $("schema-text").textContent = schema?.ddl ?? schema?.database ?? "";
}

/**
 * Собрать исходный объект формы новой записи из текущих реестров.
 *
 * Возвращает черновик с предполагаемым record_id, первой редакцией и target=null.
 * Номер и содержимое утверждаются сервером при сохранении.
 */
function newRecord() {
  return {record_id: Math.max(0,...state.latest.map(r=>r.record_id))+1,
    family_id:state.corpus.families[0]?.family_id || 1, revision:1,
    input:{query:"",schema_id:state.corpus.schemas.find(s=>"ddl" in s && !s.superseded_by)?.schema_id || "",context:[]},target:null,
    metadata:{status:"draft",reviews:[],annotation_version:state.rules.at(-1) || "0.1",domain:"",source_uses:[],derived_from:null,variant_note:"",
      preparation:{method:"manual",author:identity?.reviewer || "",author_type:identity?.reviewer_type || "human",changes:[]},
      annotation_notes:{items:[],clear_rationale:null}}};
}

/**
 * Открыть форму записи по id и необязательной revision.
 *
 * id=new создаёт форму первой редакции. При числовом id и отсутствии revision
 * открывается текущая редакция. Предыдущая редакция отображается с заблокированной
 * формой. Сохранённое содержимое остаётся в baseline для сравнения при записи.
 */
function recordPage(id, revision) {
  setPageTitle(id === "new" ? "Новая запись" : `Запись №${Number(id)}`);
  if (id === "new" && (!state.initialized || !state.corpus.schemas.some(s=>"ddl" in s && !s.superseded_by) || !state.corpus.families.length)) {
    app.innerHTML = heading("Новая запись", "Сначала подготовьте общие сведения.") + empty("Нужны схема и семейство", "Создайте пустой корпус, добавьте в реестры хотя бы одну актуальную схему БД и одно семейство.", '<a class="button primary" href="#registries">Перейти к реестрам</a>');
    return;
  }
  const saved = id === "new" ? null : state.corpus.records.find(r=>r.record_id === Number(id) && r.revision === Number(revision || state.latest.find(x=>x.record_id === Number(id))?.revision));
  if (id !== "new" && !saved) { app.innerHTML = empty("Запись не найдена", "Вернитесь к очереди и обновите данные."); return; }
  baseline = saved ? clone(saved) : null;
  editor = clone(saved || newRecord());
  activeFinding = null; selectedSpan = null; queryNeedsCheck = false; preparationTouched = false;
  const latest = state.latest.find(r=>r.record_id === editor.record_id);
  const historical = latest && editor.revision !== latest.revision;
  const schemaId = recordSchemaId(editor.input);
  const legacyInput = !Array.isArray(editor.input.context);
  const readOnly = historical || legacyInput;
  const schemas = state.corpus.schemas.filter(s=>("ddl" in s && !s.superseded_by) || s.schema_id === schemaId);
  const schemaOptions = schemas.map(s=>[s.schema_id,s.schema_id]);
  if (!schemaById(schemaId)) schemaOptions.unshift([schemaId,schemaId]);
  const next = filteredRecords().find(r=>r.record_id > editor.record_id);
  app.innerHTML = heading(id === "new" ? "Новая запись" : `Запись № ${editor.record_id}`,
    `Семейство ${editor.family_id} · ${saved ? `редакция ${editor.revision}` : "первая редакция"}`,
    `<a class="button" href="#queue">К очереди</a><a class="button" href="#family/${editor.family_id}">Семейство</a>${saved && !readOnly ? '<button data-action="new-variant">Создать вариант</button>' : ""}${next ? `<a class="button" href="#record/${next.record_id}">Следующая →</a>` : ""}`)
    + (historical ? `<div class="banner warning">Просмотр истории. Эта редакция доступна только для чтения. <a href="#record/${editor.record_id}">Открыть текущую</a></div>` : "")
    + (legacyInput && !historical ? '<div class="banner warning">Запись прежнего формата доступна для чтения.</div>' : "")
    + `<div class="status-line">${statusBadge(editor.metadata.status)}<span class="muted compact" id="save-indicator">${saved ? "Сохранённая редакция" : "Ещё не сохранена"}</span>${saved ? `<a href="#history/${editor.record_id}">История и сравнение</a>${previousApprovalLink(editor.record_id)}` : ""}</div>
    <fieldset id="editor-fieldset" ${readOnly ? "disabled" : ""}>
    <div class="editor-grid"><div class="stack">
      <section class="panel"><h2>Запрос и контекст</h2>
        ${area("Точный русский запрос", "query", editor.input.query,"query",3)}
        <div id="query-check" hidden class="banner warning">Запрос изменён. Перепроверьте все границы и обоснования. <button data-action="query-checked">Разметка перепроверена</button></div>
        <div class="two">${select("Семейство", "family-id",state.corpus.families.map(f=>[f.family_id,`${f.family_id} · ${f.description}`]),editor.family_id)}${select("Схема БД", "schema-id",schemaOptions,schemaId)}</div>
        <p class="hint" id="schema-details"></p>
        <details open><summary>${legacyInput ? "Описание БД этой редакции" : "DDL схемы БД"}</summary><pre id="schema-text"></pre></details>
        ${legacyInput
          ? area("Бизнес-контекст этой редакции", "historic-business", editor.input.context.business)
            + area("Дополнения этой редакции", "historic-additional", pretty(editor.input.context.additional), "code", 3)
          : area("Контекст · JSON-массив строк", "context", pretty(editor.input.context), "code", 4)
            + '<p class="hint">Один элемент на сведение из справочника или уточнение пользователя. Если сведений нет, оставьте [].</p>'}
      </section>
      <section class="panel"><div class="page-heading"><div><h2>Локализация проблем</h2><p class="hint">Выделите фрагмент в тексте ниже, затем добавьте находку. Координаты вычисляются автоматически.</p></div></div>
        <div class="query-preview" id="query-preview"></div>
        <p class="hint" id="selection-label">Фрагмент не выбран</p><button data-action="add-finding" id="add-finding" disabled>+ Добавить выделенный фрагмент</button>
        <div class="split-line"></div>
        ${select("Состояние разметки", "target-mode",[["unfinished","Не завершена · null"],["clear","Нет целевых проблем · []"],["issues","Есть проблемы"]],editor.target === null ? "unfinished" : editor.target.length ? "issues" : "clear")}
        <div id="findings"></div>
      </section>
      <section class="panel"><h2>Служебные сведения</h2>
        <dl class="saved-author"><dt>Автор</dt><dd id="saved-author">${saved ? esc(saved.metadata.preparation.author) : "Ещё не сохранена"}</dd></dl>
        <div class="two">
        ${field("Предметная область", "domain",editor.metadata.domain)}${select("Версия правил", "annotation-version",state.rules.map(v=>[v,v]),editor.metadata.annotation_version)}
        </div>${area("Отличие этого варианта", "variant-note",editor.metadata.variant_note)}
        <details><summary>Происхождение и связь с другими записями</summary>
          <p class="hint">source_uses содержит локальные ref_id семейства и used_for. derived_from — record_id и revision другой записи либо null.</p>
          ${area("Прямое использование источников · JSON", "source-uses",pretty(editor.metadata.source_uses),"code")}
          ${area("Родительский вариант · JSON", "derived-from",pretty(editor.metadata.derived_from),"code")}
        </details>
      </section>
    </div><aside class="stack"><div class="sticky">
      <section class="panel"><h2>Сохранение и ревью</h2>
        <p class="hint">${saved ? "Изменение содержимого создаёт новую полную редакцию. Ревью старой редакции остаётся в истории." : "Первая редакция сохраняется без унаследованных ревью."}</p>
        ${field("Автор подготовки / исправлений", "author",identity?.reviewer || editor.metadata.preparation.author)}
        <div class="two">${select("Тип автора", "author-type",[["human","Человек"],["llm","LLM"],["mixed","Совместно"]],identity?.reviewer_type || editor.metadata.preparation.author_type)}${field("Способ подготовки", "method",saved ? "manual_edit" : editor.metadata.preparation.method)}</div>
        ${area("Что подготовлено или изменено · по одному пункту на строку", "changes",saved ? "" : editor.metadata.preparation.changes.join("\n"))}
        <div class="actions"><button data-action="save-draft">Сохранить черновик</button><button class="primary" data-action="save-ready">Готово к ревью</button></div>
        <div class="split-line"></div>
        <p class="hint">Решение запишется от имени <strong id="reviewer-caption">${esc(identity?.reviewer || "не указан")}</strong>. Если содержимое изменено, принятие сохранится вместе с новой редакцией.</p>
        ${area("Комментарий ревью · причина доработки или отклонения", "review-comment", "")}
        <button class="primary wide-button" data-action="review-approved">Принять${saved ? "" : " после сохранения"}</button>
        <div class="actions"><button data-action="review-needs_revision">На доработку</button><button class="danger" data-action="review-rejected">Отклонить</button></div>
      </section>
      <section class="panel"><h2>Контроль качества</h2><ul class="checks-list"><li>Естественная русская формулировка</li><li>Учтён весь доступный контекст</li><li>Нет пропусков и лишних находок</li><li>Верны границы, классы и якоря</li><li>Отсутствующее сведение необходимо</li><li>Для [] проверен весь запрос</li></ul><div id="record-diagnostics"></div></section>
      <section class="panel"><h2>Ревью этой редакции</h2>${reviewsHTML(editor.metadata.reviews)}</section>
    </div></aside></div></fieldset>`;
  $("editor-fieldset").style.border = "0"; $("editor-fieldset").style.padding = "0";
  if (saved) $("family-id").disabled = true;
  refreshSchemaPreview();
  paintPreview(); renderFindings();
  const prefix = `records/${editor.record_id}/revisions/${editor.revision}`;
  $("record-diagnostics").innerHTML = diagnosticsHTML(state.diagnostics.filter(d=>d.path.startsWith(prefix)));
}

function reviewsHTML(reviews) {
  return reviews.length ? reviews.map(r=>`<div class="review-item">${statusBadge(r.decision)}<p><strong>${esc(r.reviewer)}</strong> · ${esc(r.reviewer_type)}</p><small>${esc(new Date(r.reviewed_at).toLocaleString("ru-RU"))}</small><p>${esc(r.comment || "Без замечаний")}</p></div>`).join("") : '<p class="hint">Ревью пока нет. Самопроверка не записывается как независимая проверка.</p>';
}

/**
 * Показать исходный query и подсветить активную находку.
 *
 * Координаты берутся из editor.target и используются в Unicode-срезах.
 * При отсутствии подходящего диапазона показывает полный текст без подсветки.
 */
function paintPreview() {
  const text = val("query");
  const issue = editor.target?.[activeFinding];
  const container = $("query-preview");
  if (issue && issue.start < issue.end && issue.end <= Array.from(text).length) {
    container.innerHTML = `${esc(slicePoints(text,0,issue.start))}<mark>${esc(slicePoints(text,issue.start,issue.end))}</mark>${esc(slicePoints(text,issue.end))}`;
  } else container.textContent = text;
}

/**
 * Перенести текущие поля находок из DOM в рабочую копию editor.
 *
 * Хранит координаты, один класс и обоснование на каждую находку. Для режима []
 * считывает общее обоснование. Вызывается перед перерисовкой и сохранением.
 */
function syncFindings() {
  if (!editor || !$("findings")) return;
  if (editor.target?.length) {
    editor.target.forEach((issue,index)=>{
      if (!$(`f-start-${index}`)) return;
      issue.start = Number(val(`f-start-${index}`)); issue.end = Number(val(`f-end-${index}`));
      issue.location_kind = val(`f-kind-${index}`);
      issue.type = val(`f-type-${index}`);
      issue.missing_information = issue.location_kind === "anchor" ? val(`f-missing-${index}`) : null;
      const note = editor.metadata.annotation_notes.items.find(n=>n.target_index === index);
      note.rationale = val(`f-rationale-${index}`);
      note.alternatives = val(`f-alternatives-${index}`).split("\n").filter(x=>x.trim());
    });
  } else if (editor.target !== null && $("clear-rationale")) {
    editor.metadata.annotation_notes.clear_rationale = val("clear-rationale");
  }
}

/**
 * Построить поля разметки по состоянию editor.target.
 *
 * Для null показывает незавершённую разметку, для [] предлагает общее
 * обоснование, для непустого массива создаёт форму на каждую находку.
 * Обоснования связываются с находками по target_index.
 */
function renderFindings() {
  if (editor.target === null) {
    $("findings").innerHTML = '<p class="hint">Разметка не завершена. Такой ответ нельзя принять или объявить готовым к ревью.</p>'; return;
  }
  if (!editor.target.length) {
    $("findings").innerHTML = area("Почему во всём запросе нет целевых проблем", "clear-rationale",editor.metadata.annotation_notes.clear_rationale || ""); return;
  }
  $("findings").innerHTML = editor.target.map((issue,index)=>{
    let note = editor.metadata.annotation_notes.items.find(n=>n.target_index === index);
    if (!note) { note = {target_index:index,rationale:"",alternatives:[]}; editor.metadata.annotation_notes.items.push(note); }
    return `<article class="finding ${activeFinding === index ? "selected" : ""}"><div class="finding-title"><strong>${index+1}. «${esc(slicePoints(val("query"),issue.start,issue.end))}»</strong><div class="actions"><button data-action="highlight" data-index="${index}">Показать</button><button data-action="remove-finding" data-index="${index}" class="danger">Убрать</button></div></div>
      <div class="three">${field("start",`f-start-${index}`,issue.start,"number")}${field("end · не включён",`f-end-${index}`,issue.end,"number")}${select("Локализация",`f-kind-${index}`,[["problem_span","Проблемный фрагмент"],["anchor","Якорь недостающего знания"]],issue.location_kind)}</div>
      ${select("Класс",`f-type-${index}`,[["","Выберите класс"],...Object.entries(state.labels.types)],issue.type)}
      <div id="missing-wrap-${index}" ${issue.location_kind === "anchor" ? "" : "hidden"}>${area("Какого необходимого сведения нет",`f-missing-${index}`,issue.missing_information || "")}</div>
      ${area("Обоснование по видимому входу",`f-rationale-${index}`,note.rationale)}
      ${area("Альтернативные трактовки · одна на строку",`f-alternatives-${index}`,note.alternatives.join("\n"))}</article>`;
  }).join("");
}

/**
 * Вернуть копию полной редакции, собранную из открытой формы.
 *
 * status задаёт запрошенную готовность. Функция считывает поля формы,
 * сортирует находки вместе с обоснованиями и пересчитывает target_index.
 * Номер редакции увеличивается на один от baseline или начинается с 1. JSON-поля формы
 * должны содержать корректный JSON.
 */
function gatherRecord(status) {
  syncFindings();
  const r = clone(editor);
  r.input = {query:val("query"),schema_id:val("schema-id"),context:JSON.parse(val("context"))};
  r.family_id = Number(val("family-id"));
  r.metadata.domain = val("domain"); r.metadata.variant_note = val("variant-note");
  r.metadata.annotation_version = val("annotation-version");
  r.metadata.source_uses = JSON.parse(val("source-uses")); r.metadata.derived_from = JSON.parse(val("derived-from"));
  r.metadata.preparation = {method:val("method"),author:val("author"),author_type:val("author-type"),changes:val("changes").split("\n").filter(x=>x.trim())};
  r.metadata.status = status; r.metadata.reviews = [];
  r.revision = baseline ? baseline.revision + 1 : 1;
  if (baseline && !preparationTouched && contentKey(r, false) === contentKey(baseline, false)) {
    // Простое ревью не приписывает проверяющему авторство исходной подготовки.
    r.metadata.preparation = clone(baseline.metadata.preparation);
  }
  // Находка и её обоснование перемещаются вместе; затем обновляется target_index.
  if (r.target?.length) {
    const combined = r.target.map((issue,index)=>({issue,note:r.metadata.annotation_notes.items.find(n=>n.target_index === index)}));
    combined.sort((a,b)=>a.issue.start-b.issue.start || a.issue.end-b.issue.end);
    r.target = combined.map(x=>x.issue);
    r.metadata.annotation_notes.items = combined.map((x,index)=>({...x.note,target_index:index}));
  }
  return r;
}

/**
 * Вернуть строку для сравнения содержимого двух редакций.
 *
 * У копии record исключаются revision, статус и ревью. При includePreparation=false
 * также исключаются сведения о подготовке.
 */
function contentKey(record, includePreparation = true) {
  const copy = clone(record);
  delete copy.revision; delete copy.metadata.reviews; delete copy.metadata.status;
  if (!includePreparation) delete copy.metadata.preparation;
  return pretty(copy);
}

/**
 * Сохранить форму со статусом status и необязательным решением decision.
 *
 * При изменении содержимого отправляет полную новую редакцию. Если содержимое
 * совпало с baseline, отправляет только ревью или смену готовности. Решение
 * ревью включает данные выбранного проверяющего. После успеха обновляет state
 * и открывает сохранённую запись.
 */
async function saveRecord(status, decision = null) {
  if (queryNeedsCheck) throw new Error("Сначала перепроверьте разметку после изменения запроса.");
  const record = gatherRecord(status);
  if (record.target?.some(finding => !finding.type)) throw new Error("Выберите класс для каждой находки.");
  let review = null;
  if (decision) review = {...currentIdentity(),reviewed_at:new Date().toISOString(),decision,comment:val("review-comment")};
  if (baseline && contentKey(record) === contentKey(baseline)) {
    if (decision) state = await api("review",{expected:state.token,record_id:baseline.record_id,revision:baseline.revision,review});
    else state = await api("status",{expected:state.token,record_id:baseline.record_id,revision:baseline.revision,status});
  } else {
    if (!record.metadata.preparation.author.trim()) throw new Error("Укажите автора подготовки или исправлений.");
    state = await api("records",{expected:state.token,record,review});
  }
  dirty = false; notify(decision ? "Ревью сохранено" : "Запись сохранена");
  if (location.hash !== `#record/${record.record_id}`) location.hash = `record/${record.record_id}`;
  else render();
}

/** Показать список семейств или сопоставление вариантов выбранного семейства id. */
function familiesPage(id) {
  setPageTitle(id ? `Семейство №${Number(id)}` : "Семейства");
  if (id) {
    const family = state.corpus.families.find(f=>f.family_id === Number(id));
    if (!family) { app.innerHTML = empty("Семейство не найдено", "Обновите список."); return; }
    const records = state.latest.filter(r=>r.family_id === family.family_id);
    app.innerHTML = heading(`Семейство № ${family.family_id}`,family.description,'<a class="button" href="#families">Все семейства</a>')
      + `<div class="history-grid">${records.map(r=>`<section class="panel"><div class="page-heading"><h2><a href="#record/${r.record_id}">Запись № ${r.record_id}</a></h2>${statusBadge(r.metadata.status)}</div><div class="query-preview">${esc(r.input.query)}</div><p>${esc(r.metadata.variant_note)}</p><h3>Контекст</h3>${schemaCaption(recordSchemaId(r.input))}<pre>${esc(pretty(r.input.context))}</pre><details><summary>DDL</summary><pre>${esc(schemaById(recordSchemaId(r.input))?.ddl)}</pre></details><h3>Разметка</h3><pre>${esc(pretty(r.target === null ? null : r.target.map(f=>({...f,text:slicePoints(r.input.query,f.start,f.end)}))))}</pre><h3>Обоснования</h3><pre>${esc(pretty(r.metadata.annotation_notes))}</pre></section>`).join("")}</div>
      <section class="panel"><h2>Исходники и известные родственники</h2>${family.references.map(ref=>{
        const source=state.corpus.sources.sources.find(s=>s.source_id===ref.source_id);
        return `<details><summary>ref ${ref.ref_id} · ${esc(source?.name || ref.source_id)} · ${esc(ref.relation_status)}</summary><p>${esc(ref.note)}</p><p class="compact">${(source?.urls || []).map(externalLink).join("<br>")}</p><pre>${esc(pretty(ref))}</pre><button data-action="source-row" data-family="${family.family_id}" data-ref="${ref.ref_id}">Показать исходную запись</button><pre id="source-row-${ref.ref_id}"></pre></details>`;
      }).join("") || '<p class="hint">Полностью собственная ситуация; внешние родственники не указаны.</p>'}</section>`;
    return;
  }
  app.innerHTML = heading("Семейства", "Связанные варианты одной ситуации проверяются вместе.",'<a class="button" href="#registries/families">Добавить семейство</a>')
    + `<section class="panel">${state.corpus.families.map(f=>`<div class="list-row"><div><a href="#family/${f.family_id}"><strong>№ ${f.family_id} · ${esc(f.description)}</strong></a><small class="muted"> · ${state.latest.filter(r=>r.family_id===f.family_id).length} записей · ${f.references.length} ссылок</small></div><a class="button" href="#family/${f.family_id}">Сравнить варианты</a></div>`).join("") || '<p class="muted">Семейств пока нет.</p>'}</section>`;
}

/** Показать сохранённые редакции записи id и их ревью от новой к старой. */
function historyPage(id) {
  setPageTitle(`История записи №${Number(id)}`);
  const history = state.corpus.records.filter(r=>r.record_id === Number(id)).sort((a,b)=>b.revision-a.revision);
  app.innerHTML = heading(`История записи № ${id}`,"Полное содержимое и собственное ревью каждой сохранённой редакции.",`<a class="button" href="#record/${Number(id)}">Текущая редакция</a>`)
    + `<div class="history-grid">${history.map((r,index)=>`<section class="panel"><div class="page-heading"><h2><a href="#record/${r.record_id}/${r.revision}">Редакция ${r.revision}</a></h2>${statusBadge(r.metadata.status)}</div><div class="query-preview">${esc(r.input.query)}</div>${schemaCaption(recordSchemaId(r.input))}<p class="hint">${esc(r.metadata.preparation.author)} · ${esc(r.metadata.preparation.author_type)} · ${esc(r.metadata.preparation.method)}</p><ul class="checks-list">${r.metadata.preparation.changes.map(c=>`<li>${esc(c)}</li>`).join("")}</ul>${index<history.length-1 ? `<h3>Изменённые части</h3><p>${["input","target","metadata"].filter(key=>pretty(r[key])!==pretty(history[index+1][key])).map(key=>`<span class="tag">${key}</span>`).join("") || "Нет изменений"}</p>` : ""}<details><summary>Полное сохранённое содержимое</summary><pre>${esc(pretty(r))}</pre></details><h3>Проверки</h3>${reviewsHTML(r.metadata.reviews)}</section>`).join("")}</div>`;
}

// Шаблоны заполняют только форму; реестр изменится после явного сохранения через API.
const registryTemplates = {
  schemas:()=>({schema_id:"",ddl:"",origins:[],superseded_by:null}),
  families:()=>({family_id:Math.max(0,...state.corpus.families.map(f=>f.family_id))+1,description:"",references:[]}),
  sources:()=>({source_id:"",name:"",urls:[],local_root:"data/raw/",version:{commit:null,files:[]},licenses:[{scope:"data",name:"Не установлена",url:null,note:"Условия требуют проверки."}]})
};

/**
 * Открыть список и редактор реестра kind.
 *
 * Для неизвестного kind открывается реестр схем. Заполнение формы выполняет
 * showRegistry, запись отправляется отдельной командой.
 */
function registriesPage(kind) {
  setPageTitle("Реестры");
  registryKind = ["schemas","families","sources"].includes(kind) ? kind : "schemas";
  const rows = registryKind === "sources" ? state.corpus.sources.sources : state.corpus[registryKind];
  const registryHint = {
    schemas:"Для изменения DDL или происхождения создайте новую схему. Прежние схемы доступны в истории.",
    families:"Можно уточнить описание и подтверждение связи, добавить ссылки. Адреса старых исходников сохраняются.",
    sources:"Версии источников неизменяемы. Для новой версии создайте новый ID."
  }[registryKind];
  app.innerHTML = heading("Реестры корпуса", "Общие схемы, семейства и закреплённые версии источников.")
    + (!state.initialized ? '<div class="banner warning">Сначала <button data-action="initialize">создайте пустой корпус</button>. После этого можно добавлять реестры.</div>' : "")
    + `<div class="actions revision-nav">${[["schemas","Схемы БД"],["families","Семейства"],["sources","Источники"]].map(([key,label])=>`<a class="button ${registryKind===key ? "primary" : ""}" href="#registries/${key}">${label}</a>`).join("")}</div>
    <div class="registry-grid"><section class="panel registry-list"><h2>Сохранённые элементы · ${rows.length}</h2>${rows.map((r,index)=>`<button data-action="registry-open" data-index="${index}"><strong>${esc(r.schema_id || r.source_id || `№ ${r.family_id}`)}</strong><small>${esc(r.schema_id ? schemaSummary(r) : r.name || r.description)}</small></button>`).join("")}<button class="subtle" data-action="registry-new">+ Новый элемент</button></section>
    <section class="panel"><h2 id="registry-title">Новый элемент</h2><p class="hint">${esc(registryHint)}</p><div id="registry-form"></div><button class="primary" data-action="registry-save" ${!state.initialized ? "disabled" : ""}>Сохранить элемент</button><div id="registry-diagnostics"></div></section></div>`;
  showRegistry(registryTemplates[registryKind]());
}

/** Заполнить поля элемента value в форме текущего реестра registryKind. */
function showRegistry(value) {
  $("registry-title").textContent = value.schema_id || value.source_id || (value.description ? `Семейство ${value.family_id}` : "Новый элемент");
  $("registry-diagnostics").textContent = "";
  const archived = registryKind === "schemas" && !("ddl" in value);
  document.querySelector('[data-action="registry-save"]').disabled = archived || !state.initialized;
  if (registryKind === "schemas") {
    const successors = state.corpus.schemas.filter(s=>s.schema_id !== value.schema_id && (("ddl" in s && !s.superseded_by) || s.schema_id === value.superseded_by));
    const replacementOptions = [["","Схема актуальна"],...successors.map(s=>[s.schema_id,s.schema_id])];
    if (value.superseded_by && !schemaById(value.superseded_by)) replacementOptions.push([value.superseded_by,value.superseded_by]);
    if (archived) {
      $("registry-form").innerHTML = schemaCaption(value.schema_id)
        + `<details open><summary>Описание БД исторической схемы</summary><pre>${esc(value.database)}</pre></details>`
        + `<details><summary>Происхождение</summary><pre>${esc(pretty(value.origins))}</pre></details>`;
      return;
    }
    $("registry-form").innerHTML = field("schema_id", "reg-id",value.schema_id)
      + select("Заменена на", "reg-successor", replacementOptions, value.superseded_by || "")
      + '<p class="hint">Отмечайте замену после перевода текущих редакций на новую схему. История сохраняет прежний DDL.</p>'
      + area("DDL схемы БД", "reg-ddl", "", "code", 10)
      + area("Происхождение · JSON-массив source_id / db_id", "reg-origins",pretty(value.origins),"code");
    $("reg-ddl").value = value.ddl;
  } else if (registryKind === "families") {
    $("registry-form").innerHTML = field("family_id", "reg-id",value.family_id,"number") + area("Описание ситуации", "reg-description",value.description)
      + area("Исходники и родственники · JSON-массив", "reg-references",pretty(value.references),"code",10)
      + '<details><summary>Формат ссылки</summary><pre>{"ref_id": 1, "source_id": "версия источника", "file": "train.json", "locator": {"kind": "field", "field": "id", "value": "ID"}, "db_id": null, "relation_status": "confirmed", "note": "Основание связи"}</pre></details>';
  } else {
    $("registry-form").innerHTML = area("Описание версии источника · JSON", "reg-source",pretty(value),"code",20)
      + '<p class="hint">local_root — относительно корня проекта, file — относительно local_root. Закрепите полный commit или path/sha256 файлов. Укажите лицензию для каждого слоя данных.</p>';
  }
}

/**
 * Открыть проверки корпуса, выгрузку и форму импорта новой партии.
 *
 * Применение импорта доступно после новой проверки текущего содержимого формы.
 */
function checksPage() {
  setPageTitle("Проверки и экспорт");
  app.innerHTML = heading("Проверки и экспорт", "Техническая целостность, состояние корпуса и подготовка модельных примеров.",'<button data-action="validate">Проверить корпус</button><button data-action="validate-deep">Проверить исходники и суммы</button>')
    + `<div class="stats">${[["Редакций в истории",state.stats.revisions],["Всего в реестре схем",state.stats.schemas],["Без проблем · []",state.stats.clear],["Не завершено · null",state.stats.unfinished]].map(([label,n])=>`<div class="stat"><span>${label}</span><strong>${n}</strong></div>`).join("")}</div>
    <div class="two"><section class="panel"><h2>Классы в текущих записях</h2>${Object.entries(state.labels.types).map(([key,label])=>`<div class="list-row"><span>${esc(label)}</span><strong>${state.stats.classes[key] || 0}</strong></div>`).join("")}</section>
    <section class="panel"><h2>Выгрузка</h2><p class="hint">Модельный JSONL содержит только input и target. Выгружаются все текущие принятые редакции, включая Test. Для обучения скачайте Train или Development в разделе <a href="#splits">«Выборки»</a>.</p><label class="checkbox"><input type="checkbox" id="human-only"> Только с последним принятием человеком</label><button class="primary" data-action="export">Скачать модельные примеры</button><div class="split-line"></div><h3>Резервная копия</h3><p class="hint">Полная история, реестры, правила и разбиение на выборки. Это отдельная копия для хранения, не обучающие данные. Временная копия в .transaction/ нужна для восстановления прерванного сохранения и удаляется после завершения операции.</p><a class="button" href="/api/backup" download>Скачать полную копию</a></section></div>
    <p class="banner">Актуальные схемы · ${state.stats.active_schemas} &nbsp; / &nbsp; Исторические · ${state.stats.historical_schemas} &nbsp; / &nbsp; Уникальные DDL в текущих записях · ${state.stats.unique_ddl}</p>
    <section class="panel"><h2>Результаты проверок</h2><div id="all-diagnostics">${diagnosticsHTML(state.diagnostics)}</div></section>
    <section class="panel"><h2>Импорт подготовленной партии</h2><p class="hint">JSON-объект с records, families, schemas и sources (format_version / sources). Указывайте только новые сущности и новые полные редакции; история не перезаписывается. Пример структуры можно получить из API /api/state → corpus. Сначала выполняется просмотр без записи.</p>
      <label>Файл партии<input type="file" id="import-file" accept=".json,application/json"></label>
      ${area("Содержимое партии · JSON", "import-body",pretty({records:[],families:[],schemas:[],sources:{format_version:"0.1",sources:[]}}),"code",8)}
      <div class="actions"><button data-action="import-preview">Проверить партию</button><button class="primary" data-action="import-apply" id="import-apply" disabled>Добавить проверенную партию</button></div><div id="import-results"></div></section>`;
  importPreview = null;
}

/**
 * Открыть просмотр выпусков и форму публикации правил разметки.
 *
 * При наличии выпусков загружает текст последнего из списка state.rules.
 */
async function rulesPage() {
  setPageTitle("Правила разметки");
  app.innerHTML = heading("Правила разметки", "Каждая опубликованная версия сохраняется неизменной.")
    + `<div class="two"><section class="panel">${select("Версия", "rules-version",state.rules.map(v=>[v,v]),state.rules.at(-1))}<pre class="rules-content" id="rules-content"></pre></section>
    <section class="panel"><h2>Опубликовать новую версию</h2><p class="hint">Новый выпуск сохраняется в docs/annotation_rules/. При содержательном изменении правил создайте новую версию. Существующие записи автоматически не перемаркируются.</p>${field("Версия · например 0.2", "new-rules-version")}${area("Полный текст правил · Markdown", "new-rules-content","","code",18)}<button class="primary" data-action="rules-save">Опубликовать выпуск</button></section></div>`;
  if (state.rules.length) await showRules(); else $("rules-content").textContent = "В docs/annotation_rules/ пока нет выпусков. Добавьте первый через форму публикации.";
}

/** Запросить текст выбранной версии правил и показать его как обычный текст. */
async function showRules() { $("rules-content").textContent = (await api(`rules/${encodeURIComponent(val("rules-version"))}`)).content; }

/**
 * Открыть экран из location.hash и сбросить рабочее состояние предыдущей формы.
 *
 * Маршрут может содержать ID объекта и номер редакции. Подтверждение ухода
 * с несохранёнными правками выполняется обработчиком hashchange.
 */
async function render() {
  const [page,id,revision] = (location.hash.slice(1) || "queue").split("/");
  editor = null; baseline = null; dirty = false;
  document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("active",a.hash === `#${page}` || (page === "record" && a.hash === "#queue") || (page === "family" && a.hash === "#families")));
  if (page === "record") recordPage(id,revision);
  else if (page === "families") familiesPage();
  else if (page === "family") familiesPage(id);
  else if (page === "history") historyPage(id);
  else if (page === "registries") registriesPage(id);
  else if (page === "splits") {
    setPageTitle("Выборки");
    await showSplits({app, api, esc, heading, notify, state, load, render});
  }
  else if (page === "checks") checksPage();
  else if (page === "rules") await rulesPage();
  else queue();
}

/**
 * Выполнить действие name из элемента target с атрибутами data-action.
 *
 * Локальные действия обновляют форму или экран. Запись вызывает API
 * с отпечатком текущего состояния, а применение импорта использует отпечаток
 * его предварительной проверки. Ошибки передаются обработчику клика.
 */
async function action(name, target) {
  if (name === "initialize") { state = await api("initialize",{expected:state.token}); dirty=false; await render(); notify("Пустой корпус создан"); }
  else if (name === "refresh") { if (dirty && !confirm("Отбросить несохранённые изменения и перечитать корпус?")) return; await load(); await render(); }
  else if (name === "reset-filters") { filters = {search:"",status:"",type:"",family:"",source:"",domain:""}; queue(); }
  else if (name === "query-checked") { queryNeedsCheck=false; $("query-check").hidden=true; }
  else if (name === "new-variant") {
    if (dirty) throw new Error("Сначала сохраните или отмените изменения текущей записи.");
    const source=clone(baseline);
    // Вариант получает новый record_id и derived_from; до сохранения он существует лишь в форме.
    recordPage("new");
    editor.input=clone(source.input); editor.family_id=source.family_id;
    editor.target=clone(source.target); editor.metadata=clone(source.metadata);
    editor.metadata.reviews=[]; editor.metadata.status="draft";
    editor.metadata.derived_from={record_id:source.record_id,revision:source.revision};
    editor.metadata.variant_note=""; editor.metadata.preparation={method:"manual_adaptation",author:identity?.reviewer || "",author_type:identity?.reviewer_type || "human",changes:[]};
    $("query").value=editor.input.query; $("family-id").value=editor.family_id; $("schema-id").value=editor.input.schema_id;
    $("context").value=pretty(editor.input.context);
    $("domain").value=editor.metadata.domain; $("annotation-version").value=editor.metadata.annotation_version;
    $("derived-from").value=pretty(editor.metadata.derived_from); $("source-uses").value=pretty(editor.metadata.source_uses);
    $("author").value=editor.metadata.preparation.author; $("method").value=editor.metadata.preparation.method;
    $("target-mode").value=editor.target===null ? "unfinished" : editor.target.length ? "issues" : "clear";
    refreshSchemaPreview();
    history.replaceState(null,"","#record/new"); previousHash=location.hash;
    renderFindings(); paintPreview(); markDirty(); notify("Новый вариант: измените формулировку или контекст и проверьте разметку.");
  }
  else if (name === "add-finding") {
    if (!selectedSpan) return;
    syncFindings(); editor.target ??= [];
    editor.metadata.annotation_notes.clear_rationale = null;
    editor.target.push({start:selectedSpan.start,end:selectedSpan.end,location_kind:"problem_span",type:"",missing_information:null});
    editor.metadata.annotation_notes.items.push({target_index:editor.target.length-1,rationale:"",alternatives:[]});
    $("target-mode").value = "issues"; activeFinding=editor.target.length-1; renderFindings(); paintPreview(); markDirty();
  } else if (name === "remove-finding") {
    syncFindings(); const index=Number(target.dataset.index);
    editor.target.splice(index,1); editor.metadata.annotation_notes.items.splice(index,1);
    editor.metadata.annotation_notes.items.forEach((n,i)=>n.target_index=i);
    if (!editor.target.length) { editor.target=null; $("target-mode").value="unfinished"; }
    activeFinding=null; renderFindings(); paintPreview(); markDirty();
  } else if (name === "highlight") { syncFindings(); activeFinding=Number(target.dataset.index); paintPreview(); renderFindings(); }
  else if (name === "save-draft") await saveRecord("draft");
  else if (name === "save-ready") await saveRecord("ready_for_review");
  else if (name.startsWith("review-")) await saveRecord("ready_for_review",name.slice(7));
  else if (name === "registry-new") { if (dirty && !confirm("Отбросить изменения формы?")) return; showRegistry(registryTemplates[registryKind]()); dirty=false; }
  else if (name === "registry-open") {
    if (dirty && !confirm("Отбросить изменения формы?")) return;
    const rows=registryKind === "sources" ? state.corpus.sources.sources : state.corpus[registryKind]; showRegistry(rows[Number(target.dataset.index)]); dirty=false;
  } else if (name === "registry-save") {
    let value;
    if (registryKind === "schemas") {
      const schemaId = val("reg-id");
      const ddl = val("reg-ddl");
      const saved = schemaById(schemaId);
      value = {
        schema_id:schemaId,
        ddl:saved?.ddl?.replace(/\r\n?/g,"\n") === ddl ? saved.ddl : ddl,
        origins:JSON.parse(val("reg-origins")),
        superseded_by:val("reg-successor") || null
      };
    }
    else if (registryKind === "families") value={family_id:Number(val("reg-id")),description:val("reg-description"),references:JSON.parse(val("reg-references"))};
    else value=JSON.parse(val("reg-source"));
    state=await api("registries",{expected:state.token,kind:registryKind,value}); dirty=false; registriesPage(registryKind); notify("Элемент сохранён");
  } else if (name === "validate" || name === "validate-deep") {
    target.disabled=true;
    try { const result=await api(`validation?deep=${name === "validate-deep"}`); $("all-diagnostics").innerHTML=diagnosticsHTML(result.diagnostics); notify("Проверка завершена"); }
    finally { target.disabled=false; }
  } else if (name === "export") {
    const response=await fetch(`/api/export?human_only=${$("human-only").checked}`);
    if (!response.ok) { const body=await response.json(); $("all-diagnostics").innerHTML=diagnosticsHTML(body.diagnostics || []); throw new Error(body.message); }
    const link=document.createElement("a"); link.href=URL.createObjectURL(await response.blob()); link.download="model-examples.jsonl"; link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  } else if (name === "import-preview") {
    importPreview=val("import-body"); importToken=state.token;
    const result=await api("import",{expected:importToken,batch:JSON.parse(importPreview),preview:true});
    $("import-results").innerHTML=`<p>Новых редакций: ${result.counts.records}, семейств: ${result.counts.families}, схем: ${result.counts.schemas}, источников: ${result.counts.sources}.</p>`+diagnosticsHTML(result.diagnostics);
    $("import-apply").disabled=result.diagnostics.some(d=>d.severity === "error");
  } else if (name === "import-apply") {
    if (val("import-body") !== importPreview) throw new Error("Партия изменилась. Выполните проверку заново.");
    state=await api("import",{expected:importToken,batch:JSON.parse(importPreview),preview:false}); dirty=false; checksPage(); notify("Партия добавлена");
  } else if (name === "rules-save") {
    state=await api("rules",{expected:state.token,version:val("new-rules-version"),content:val("new-rules-content")}); dirty=false; await rulesPage(); notify("Новый выпуск сохранён");
  } else if (name === "source-row") {
    const result=await api(`families/${target.dataset.family}/references/${target.dataset.ref}`);
    $(`source-row-${target.dataset.ref}`).textContent=pretty(result.row);
  }
}

// Делегирование событий сохраняет обработчики при замене содержимого экрана через innerHTML.
document.addEventListener("click", async event=>{
  const button=event.target.closest("[data-action]"); if (!button) return;
  event.preventDefault();
  try { await action(button.dataset.action,button); }
  catch(error) { notify(error.message,true); }
});

app.addEventListener("input", event=>{
  if (event.target.closest("#split-view")) return;
  const id=event.target.id;
  if (["author","author-type","method","changes"].includes(id)) preparationTouched=true;
  if (id.startsWith("filter-")) { filters[id.slice(7)]=event.target.value; renderQueueRows(); return; }
  if (id === "query") {
    // Изменённый запрос требует явной перепроверки: прежние координаты могут указывать на другой текст.
    if (editor.target !== null) { queryNeedsCheck=true; $("query-check").hidden=false; }
    selectedSpan=null; $("add-finding").disabled=true; paintPreview();
  }
  if (id === "import-body") { $("import-apply").disabled=true; importPreview=null; }
  if (id !== "review-comment") markDirty();
});

app.addEventListener("change", async event=>{
  if (event.target.closest("#split-view")) return;
  const id=event.target.id;
  if (["author","author-type","method","changes"].includes(id)) preparationTouched=true;
  try {
    if (id.startsWith("filter-")) { filters[id.slice(7)]=event.target.value; renderQueueRows(); return; }
    if (id === "schema-id") refreshSchemaPreview();
    if (id === "target-mode") {
      const mode=val(id); syncFindings();
      if (editor.target?.length && mode !== "issues" && !confirm("Убрать все находки и их обоснования из текущего черновика?")) { $(id).value="issues"; return; }
      if (mode === "unfinished") { editor.target=null; editor.metadata.annotation_notes={items:[],clear_rationale:null}; }
      else if (mode === "clear") { editor.target=[]; editor.metadata.annotation_notes={items:[],clear_rationale:""}; }
      else if (!editor.target?.length) { editor.target=null; $(id).value="unfinished"; notify("Выделите фрагмент и добавьте первую находку."); }
      activeFinding=null; renderFindings(); paintPreview();
    }
    if (id.startsWith("f-kind-")) { syncFindings(); renderFindings(); }
    if (id === "rules-version") { await showRules(); return; }
    if (id === "import-file" && event.target.files[0]) { $("import-body").value=await event.target.files[0].text(); $("import-apply").disabled=true; importPreview=null; }
    if (id !== "review-comment" && id !== "human-only") markDirty();
  } catch(error) { notify(error.message,true); }
});

app.addEventListener("mouseup",event=>{
  const preview=event.target.closest("#query-preview"); if (!preview) return;
  selectedSpan=selectionOffsets(preview);
  $("add-finding").disabled=!selectedSpan;
  $("selection-label").textContent=selectedSpan ? `«${selectedSpan.text}» · [${selectedSpan.start}:${selectedSpan.end}] · Unicode` : "Фрагмент не выбран";
});

$("identity-button").addEventListener("click",openIdentityDialog);
$("reviewer-type").addEventListener("change", updateIdentityOptions);
$("reviewer-name").addEventListener("input",()=>{
  $("reviewer-name").setCustomValidity("");
  const match=uniqueIdentityMatch(val("reviewer-name"),knownIdentities());
  if (match) { $("reviewer-type").value=match.reviewer_type; updateIdentityOptions(); }
});
$("identity-form").addEventListener("submit",event=>{
  if (event.submitter?.value !== "save") return;
  const chosen=canonicalIdentity(val("reviewer-name"),val("reviewer-type"),knownIdentities());
  if (!chosen.reviewer) {
    event.preventDefault(); $("reviewer-name").setCustomValidity("Выберите или введите имя проверяющего."); $("reviewer-name").reportValidity(); return;
  }
  identity=chosen;
  rememberedIdentities=identityChoices(null,rememberedIdentities,identity);
  localStorage.setItem("corpus-reviewer-options",JSON.stringify(rememberedIdentities));
  localStorage.setItem("corpus-reviewer",JSON.stringify(identity)); updateIdentityLabel();
  if ($("reviewer-caption")) $("reviewer-caption").textContent=identity.reviewer;
  if ($("author") && !val("author")) { $("author").value=identity.reviewer; $("author-type").value=identity.reviewer_type; }
});
// Защита несохранённой формы дополняет серверную проверку конфликтов, но не заменяет её.
window.addEventListener("beforeunload",event=>{ if(dirty){event.preventDefault();event.returnValue="";} });
window.addEventListener("hashchange",async()=>{
  if (dirty && !confirm("Покинуть форму без сохранения изменений?")) { history.replaceState(null,"",previousHash); return; }
  previousHash=location.hash;
  try { await render(); window.scrollTo(0,0); } catch(error){notify(error.message,true);}
});

updateIdentityLabel();
try { await load(); await render(); }
catch(error) { app.innerHTML=empty("Не удалось открыть корпус",error.message,'<button data-action="refresh">Повторить загрузку</button>'); }
