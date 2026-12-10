/**
 * Перевести выделение внутри DOM-контейнера в координаты корпуса.
 *
 * container содержит исходный запрос. selection по умолчанию берётся из окна.
 * Возвращает {start, end, text}, где start и исключённый end отсчитываются
 * в кодовых точках Unicode от начала контейнера. Для пустого выделения
 * или границ за пределами контейнера возвращает null.
 *
 * DOM использует смещения UTF-16. Подсчёт через Array.from даёт те же
 * координаты, что индексация строк Python, в том числе для emoji.
 */
export function selectionOffsets(container, selection = window.getSelection()) {
  if (!selection || !selection.rangeCount || selection.isCollapsed) return null;
  const range = selection.getRangeAt(0);
  if (!container.contains(range.startContainer) || !container.contains(range.endContainer)) return null;
  // Диапазон от начала контейнера работает и при наличии вложенного <mark>.
  const before = document.createRange();
  before.selectNodeContents(container);
  before.setEnd(range.startContainer, range.startOffset);
  const start = Array.from(before.toString()).length;
  const text = range.toString();
  return {start, end: start + Array.from(text).length, text};
}

/**
 * Вернуть срез text от start до исключённого end в кодовых точках Unicode.
 *
 * Используется для отображения находок, координаты которых вычислены
 * по правилам корпуса и Python.
 */
export function slicePoints(text, start, end) {
  return Array.from(text).slice(start, end).join("");
}
