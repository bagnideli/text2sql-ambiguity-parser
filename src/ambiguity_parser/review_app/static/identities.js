// Подсказки для новых действий: авторы и ревью в сохранённой истории не переименовываются.
const builtins = [{reviewer:"bagnideli", reviewer_type:"human"}];
const cleanName = value => typeof value === "string" ? value.trim().replace(/\s+/gu, " ") : "";
const nameKey = value => cleanName(value).toLowerCase();
const validType = type => type === "human" || type === "llm";

/**
 * Собрать варианты из предустановок, корпуса и памяти этого браузера.
 * Ключ включает тип проверяющего: одинаковое имя человека и LLM не сливается.
 * При различиях только в регистре или пробелах сохраняется первый известный вариант.
 */
export function identityChoices(corpus, remembered, current) {
  const candidates = [...builtins];
  for (const record of corpus?.records || []) {
    const metadata = record.metadata;
    candidates.push(...(metadata?.reviews || []));
    const preparation = metadata?.preparation;
    if (preparation) candidates.push({reviewer:preparation.author, reviewer_type:preparation.author_type});
  }
  if (Array.isArray(remembered)) candidates.push(...remembered);
  if (current) candidates.push(current);
  const result = new Map();
  for (const candidate of candidates) {
    if (!candidate || !validType(candidate.reviewer_type)) continue;
    const reviewer = cleanName(candidate.reviewer);
    if (!reviewer) continue;
    const key = `${candidate.reviewer_type}:${nameKey(reviewer)}`;
    if (!result.has(key)) result.set(key, {reviewer, reviewer_type:candidate.reviewer_type});
  }
  return [...result.values()];
}

/** Использовать известное написание имени или подготовить новый вариант без лишних пробелов. */
export function canonicalIdentity(name, type, choices) {
  const match = choices.find(item=>item.reviewer_type === type && nameKey(item.reviewer) === nameKey(name));
  return match || {reviewer:cleanName(name), reviewer_type:type};
}

/** Определить тип по имени только при единственном совпадении; неоднозначность не угадывается. */
export function uniqueIdentityMatch(name, choices) {
  const matches = choices.filter(item=>nameKey(item.reviewer) === nameKey(name));
  return matches.length === 1 ? matches[0] : null;
}
