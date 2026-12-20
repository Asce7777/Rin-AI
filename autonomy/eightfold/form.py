"""Read and fill a live Eightfold application form.

The form is read as it is right now, every time: no stored snapshot has to match
it. Fields are identified by the platform's own conventions, which are the same
for every employer:

    <input id="X">                         text / tel / email
    <input role="combobox" aria-controls>  dropdown; label via aria-labelledby="X_label"
    <input type="file">                    resume upload
    <div id="Q" aria-labelledby="Q_legend"> tick-box question: the block is the question,
        <input type="checkbox" name="Q">    each box inside it one of its options
    [data-test-id="submitApplicationButton"]

Personal values are never returned from the page: for typed fields only
"filled or not" comes back; choice fields return the selected option label.
"""
from __future__ import annotations

from autonomy.eightfold.facts import norm

FORM_READY = """() => !!(document.querySelector('[data-test-id="submitApplicationButton"]') ||
    document.querySelector('[data-test-id="updateApplicationButton"]') ||
    document.querySelector('#auth-entry-email-input') ||
    document.querySelector('input[type="password"]'))"""

SNAPSHOT = r"""() => {
  const compact = v => String(v || '').replace(/\s+/g, ' ').trim();
  const visible = el => {
    if (!el || !el.getClientRects().length) return false;
    for (let node = el; node && node.nodeType === 1; node = node.parentElement) {
      const style = getComputedStyle(node);
      if (style.display === 'none' || style.visibility === 'hidden' || node.hasAttribute('hidden')) return false;
    }
    return true;
  };
  const byId = id => id ? document.getElementById(id) : null;
  const submit = document.querySelector('[data-test-id="submitApplicationButton"]');
  const update = document.querySelector('[data-test-id="updateApplicationButton"]');
  const root = (submit && submit.closest('form')) ||
      document.querySelector('form[aria-describedby="hook-form-required-fields-note"]') ||
      (submit ? document.body : null);
  const result = {form: !!root, fields: [], legal: [], errors: [],
      submit: submit ? {enabled: !submit.disabled && submit.getAttribute('aria-disabled') !== 'true', text: compact(submit.textContent)} : null,
      update_only: !submit && !!update};
  if (!root) return result;
  window.__rinSeq = window.__rinSeq || 0;
  const labelOf = el => {
    const aria = compact(el.getAttribute('aria-label'));
    const ids = compact(el.getAttribute('aria-labelledby')).split(' ').filter(Boolean);
    const joined = compact(ids.map(id => (byId(id) || {}).textContent || '').join(' '));
    if (joined) return joined;
    if (aria) return aria;
    if (el.id) { try { const l = root.querySelector('label[for=' + JSON.stringify(el.id) + ']'); if (l) return compact(l.textContent); } catch (_) {} }
    const wrap = el.closest('label');
    return wrap ? compact(wrap.textContent) : '';
  };
  const requiredOf = el => {
    if (el.required || el.getAttribute('aria-required') === 'true') return true;
    const ids = compact(el.getAttribute('aria-labelledby')).split(' ').filter(Boolean);
    const labels = ids.map(byId).filter(Boolean);
    if (el.id) { try { const l = root.querySelector('label[for=' + JSON.stringify(el.id) + ']'); if (l) labels.push(l); } catch (_) {} }
    return labels.some(l => /(^|[\s_-])required/i.test(String(l.className || '')));
  };
  const sectionOf = el => {
    const region = el.closest('[role="region"][aria-labelledby]');
    return region ? compact((byId(region.getAttribute('aria-labelledby')) || {}).textContent) : '';
  };
  const errorOf = el => {
    const ids = compact(el.getAttribute('aria-describedby')).split(' ').filter(Boolean);
    if (el.id) ids.push(el.id + '_error');
    for (const id of ids) { const node = byId(id); if (node && /error/i.test(id) && visible(node) && compact(node.textContent)) return compact(node.textContent).slice(0, 300); }
    return '';
  };
  const radios = new Map();
  const checks = new Map();
  const tidy = text => compact(text).replace(/^[\s,;:.\-]+/, '');
  for (const el of root.querySelectorAll('input, textarea, select, [role="combobox"]')) {
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (type === 'hidden' || type === 'submit' || type === 'button' || el.name === 'g-recaptcha-response') continue;
    if (el.tagName !== 'INPUT' && el.tagName !== 'TEXTAREA' && el.tagName !== 'SELECT' && el.querySelector('input')) continue;
    if (!el.dataset.rin) el.dataset.rin = String(++window.__rinSeq);
    const role = el.getAttribute('role');
    let kind = 'text';
    if (type === 'file') kind = 'file';
    else if (type === 'checkbox') kind = 'checkbox';
    else if (type === 'radio') kind = 'radio';
    else if (el.tagName === 'SELECT') kind = 'select';
    else if (role === 'combobox') kind = (el.getAttribute('aria-controls') || el.getAttribute('aria-owns')) ? 'combobox' : 'date';
    else if (el.tagName === 'TEXTAREA') kind = 'textarea';
    const labelled = compact(el.getAttribute('aria-labelledby')).split(' ').filter(Boolean)[0] || '';
    let label = labelOf(el);
    if (kind === 'file' && !label) label = sectionOf(el) || 'Resume';
    if (kind === 'checkbox') {
      // A tick-box question is a block labelled by "<question id>_legend" holding one box per
      // option. The question is the block: "Ethnicity" with seven boxes is one question that
      // needs one tick, and "I accept the terms" with a single "Yes" box is that statement.
      const block = el.closest('[aria-labelledby$="_legend"]');
      const legend = block ? tidy(compact(block.getAttribute('aria-labelledby')).split(' ').map(id => (byId(id) || {}).textContent || '').join(' ')) : '';
      if (block && legend) {
        const id = block.id || el.name || legend;
        if (!checks.has(id)) {
          checks.set(id, {rid: el.dataset.rin, key: id.slice(0, 300), label: legend.slice(0, 600), kind: 'checkbox', required: false,
            visible: false, disabled: true, readonly: false, filled: false, value: '', invalid: false, error: errorOf(el),
            section: sectionOf(el), options: [], rids: [], ticked: []});
        }
        const entry = checks.get(id);
        entry.options.push(tidy(label)); entry.rids.push(el.dataset.rin); entry.ticked.push(!!el.checked);
        entry.required = entry.required || requiredOf(el) || block.getAttribute('aria-required') === 'true';
        entry.visible = entry.visible || visible(el) || visible(block);
        entry.disabled = entry.disabled && !!el.disabled;
        entry.invalid = entry.invalid || el.getAttribute('aria-invalid') === 'true' || block.getAttribute('aria-invalid') === 'true';
        continue;
      }
    }
    if (kind === 'radio') {
      const group = el.closest('[role="radiogroup"], fieldset');
      const name = el.name || (group && group.id) || el.dataset.rin;
      const title = group ? compact(group.getAttribute('aria-label') || ((group.querySelector('legend') || byId(group.getAttribute('aria-labelledby'))) || {}).textContent) : '';
      if (!radios.has(name)) {
        radios.set(name, {rid: el.dataset.rin, key: 'radio:' + name, label: tidy(title || label), kind: 'radio',
          required: requiredOf(el) || !!(group && group.getAttribute('aria-required') === 'true'), visible: visible(el) || visible(el.closest('label') || el),
          disabled: el.disabled, readonly: false, filled: false, value: '', invalid: false, error: '', section: sectionOf(el), options: [], rids: []});
      }
      const entry = radios.get(name);
      entry.options.push(tidy(label)); entry.rids.push(el.dataset.rin);
      if (el.checked) { entry.filled = true; entry.value = tidy(label); }
      continue;
    }
    const value = kind === 'checkbox' ? (el.checked ? 'checked' : '') : kind === 'select'
        ? compact((el.selectedOptions[0] || {}).textContent) : String(el.value || '');
    const choice = kind === 'combobox' || kind === 'select' || kind === 'checkbox' || kind === 'date';
    result.fields.push({
      rid: el.dataset.rin, key: (labelled.replace(/_label$/, '') || el.id || ('label:' + label)).slice(0, 300),
      label: label.slice(0, 600), kind, required: requiredOf(el), visible: kind === 'file' ? true : visible(el),
      disabled: !!el.disabled || el.getAttribute('aria-disabled') === 'true',
      readonly: !!el.readOnly && kind !== 'combobox' || el.getAttribute('aria-readonly') === 'true',
      filled: kind === 'checkbox' ? el.checked : compact(value).length > 0,
      value: choice ? compact(value).slice(0, 300) : '',
      invalid: el.getAttribute('aria-invalid') === 'true', error: errorOf(el), section: sectionOf(el),
      options: kind === 'select' ? [...el.options].map(o => compact(o.textContent)).filter(Boolean) : null,
    });
  }
  for (const entry of radios.values()) result.fields.push(entry);
  for (const entry of checks.values()) {
    const ticked = entry.options.filter((_, index) => entry.ticked[index]);
    entry.filled = ticked.length > 0;
    if (entry.options.length === 1) {
      // One box: an ordinary tick-box whose label is the question, not the word on the box.
      if (!/^(yes|i agree|agree|i accept|accept)$/i.test(entry.options[0])) entry.label = (entry.label + ': ' + entry.options[0]).slice(0, 600);
      entry.value = entry.filled ? 'checked' : '';
      entry.options = null;
    } else {
      entry.kind = 'checkgroup';
      entry.value = ticked.join(' | ').slice(0, 300);
    }
    delete entry.ticked;
    result.fields.push(entry);
  }
  const blocky = 'P,DIV,UL,OL,LI,TABLE,SECTION,ARTICLE,FORM,H1,H2,H3,H4,H5,H6,LABEL,INPUT,TEXTAREA,SELECT,BUTTON';
  const seen = new Set();
  for (const el of root.querySelectorAll('p, li, div')) {
    if (el.closest('label, button, [role="listbox"], [role="option"], [role="dialog"], nav, header, footer')) continue;
    if ([...el.children].some(child => blocky.split(',').includes(child.tagName))) continue;
    const text = compact(el.textContent);
    if (text.length < 60 || seen.has(text) || !visible(el)) continue;
    seen.add(text);
    result.legal.push(text.slice(0, 6000));
    if (result.legal.length >= 80) break;
  }
  for (const el of root.querySelectorAll('[id$="_error"], [role="alert"]')) {
    const text = compact(el.textContent);
    if (text && visible(el) && !result.errors.includes(text)) result.errors.push(text.slice(0, 300));
    if (result.errors.length >= 20) break;
  }
  return result;
}"""

_OPTIONS = r"""el => {
  const compact = v => String(v || '').replace(/\s+/g, ' ').trim();
  const ids = ((el.getAttribute('aria-controls') || '') + ' ' + (el.getAttribute('aria-owns') || '')).trim().split(/\s+/).filter(Boolean);
  const out = [];
  for (const id of ids) {
    const menu = document.getElementById(id);
    if (!menu || !menu.getClientRects().length) continue;
    [...menu.querySelectorAll('[role="option"]')].forEach((option, index) => {
      if (!option.getClientRects().length) return;
      out.push({list: id, index, label: compact(option.getAttribute('aria-label') || option.textContent),
        selected: option.getAttribute('aria-selected') === 'true',
        disabled: option.getAttribute('aria-disabled') === 'true' || !!option.disabled});
    });
  }
  return out;
}"""


class FieldError(Exception):
    """A single field could not be operated; the message is safe to show."""


def snapshot(page) -> dict:
    return page.evaluate(SNAPSHOT)


def control(page, field):
    return page.locator(f'[data-rin="{field["rid"]}"]')


def _menu(page, field, *, search: str | None = None, timeout: float = 4000) -> list[dict]:
    """Open a dropdown and return its visible options."""
    target = control(page, field)
    target.scroll_into_view_if_needed(timeout=timeout)
    target.click(timeout=timeout)
    if search:
        try:
            target.fill(search, timeout=timeout)
        except Exception:  # read-only dropdown input: options are not filterable
            pass
    deadline = page.evaluate("() => performance.now()") + timeout
    options: list[dict] = []
    while True:
        options = target.evaluate(_OPTIONS)
        if options:
            # Let a filtered / lazily rendered list settle before trusting it.
            page.wait_for_timeout(120)
            settled = target.evaluate(_OPTIONS)
            if len(settled) == len(options):
                return settled
            options = settled
        if page.evaluate("() => performance.now()") > deadline:
            return options
        page.wait_for_timeout(100)


_MENU_OPEN = r"""el => {
  const ids = ((el.getAttribute('aria-controls') || '') + ' ' + (el.getAttribute('aria-owns') || '')).trim().split(/\s+/).filter(Boolean);
  return el.getAttribute('aria-expanded') === 'true' ||
      ids.some(id => { const menu = document.getElementById(id); return !!menu && menu.getClientRects().length > 0 &&
          menu.querySelector('[role="option"]') !== null && getComputedStyle(menu).visibility !== 'hidden'; });
}"""


def _close_menu(page, field) -> None:
    """Make sure a dropdown is really closed: an open list covers the next field."""
    target = control(page, field)
    attempts = (lambda: target.press("Escape", timeout=1500),
                lambda: page.keyboard.press("Tab"),
                lambda: target.evaluate("el => el.blur()"),
                lambda: page.mouse.click(3, 3))
    try:
        for attempt in attempts:
            if not target.evaluate(_MENU_OPEN):
                return
            try:
                attempt()
            except Exception:
                pass
            for _ in range(8):
                page.wait_for_timeout(60)
                if not target.evaluate(_MENU_OPEN):
                    return
    except Exception:
        pass


def read_options(page, field) -> list[str]:
    """Option labels of a choice field, without changing its value."""
    if field["kind"] in {"select", "radio", "checkgroup"}:
        return list(field.get("options") or [])
    if field["kind"] != "combobox":
        return []
    try:
        return [item["label"] for item in _menu(page, field) if not item["disabled"]]
    finally:
        _close_menu(page, field)


def choose(page, field, pick, *, search: str | None = None) -> str:
    """Select one option. ``pick(labels) -> label | None`` decides which.

    Returns the chosen label. Raises FieldError with the available options when
    nothing matches.
    """
    if field["kind"] == "select":
        label = pick(list(field.get("options") or []))
        if label is None:
            raise FieldError("no matching option")
        control(page, field).select_option(label=label, timeout=4000)
        return label
    if field["kind"] == "radio":
        options = list(field.get("options") or [])
        label = pick(options)
        if label is None:
            raise FieldError("no matching option")
        target = page.locator(f'[data-rin="{field["rids"][options.index(label)]}"]')
        target.check(timeout=4000, force=True)
        return label
    if field["kind"] == "checkgroup":
        # A tick-box question: tick the chosen option and clear the others, so the
        # answer is exactly the one that was picked.
        options = list(field.get("options") or [])
        label = pick(options)
        if label is None:
            raise FieldError("no matching option")
        for option, rid in zip(options, field["rids"]):
            box = page.locator(f'[data-rin="{rid}"]')
            if box.is_checked() != (option == label):
                box.set_checked(option == label, timeout=4000, force=True)
        return label
    options = _menu(page, field)
    usable = [item for item in options if not item["disabled"]]
    label = pick([item["label"] for item in usable])
    if label is None and search:
        # Long lists (country codes) only render what matches the typed text.
        _close_menu(page, field)
        options = _menu(page, field, search=search)
        usable = [item for item in options if not item["disabled"]]
        label = pick([item["label"] for item in usable])
        if label is None:
            try:
                control(page, field).fill("", timeout=2000)
            except Exception:
                pass
    if label is None:
        _close_menu(page, field)
        raise FieldError("no matching option")
    item = next(entry for entry in usable if entry["label"] == label)
    if item["selected"]:
        # Clicking an already selected option toggles it off on this platform.
        _close_menu(page, field)
        return label
    page.locator(f'[id="{item["list"]}"] [role="option"]').nth(item["index"]).click(timeout=4000)
    target = control(page, field)
    for _ in range(30):
        if target.get_attribute("aria-expanded") != "true" and target.evaluate("el => String(el.value || '').trim().length > 0"):
            return label
        page.wait_for_timeout(100)
    _close_menu(page, field)
    if not target.evaluate("el => String(el.value || '').trim().length > 0"):
        raise FieldError("the site did not keep the selection")
    return label


def fill_text(page, field, value: str) -> str:
    """Type a value, unless the field already holds it.

    Returns 'kept' when the site had already filled in the same value (however it
    formatted it), 'kept_locked' for a locked field holding something else, and
    'filled' when Rin typed it.
    """
    target = control(page, field)
    same = target.evaluate(
        "(el, expected) => String(el.value || '').replace(/\\s+/g, ' ').trim().toLowerCase() === expected", norm(value))
    if not same and field["kind"] in {"text", "textarea"} and "phone" in norm(field["label"]):
        same = target.evaluate("(el, expected) => { const digits = String(el.value || '').replace(/\\D/g, '');"
                               " return digits.length >= 7 && digits.endsWith(expected); }", value)
    if same:
        return "kept"
    if field["readonly"] or field["disabled"]:
        # A locked field belongs to the signed-in account (its email, for one); it
        # cannot be changed here, so the account's value stands.
        return "kept_locked"
    target.scroll_into_view_if_needed(timeout=4000)
    target.fill(value, timeout=4000)
    target.dispatch_event("blur")
    return "filled"


def set_checkbox(page, field, checked: bool) -> None:
    target = control(page, field)
    if target.is_checked() != checked:
        target.set_checked(checked, timeout=4000, force=True)


def field_state(page, field) -> dict:
    """Fresh validity of one field after filling it."""
    return control(page, field).evaluate(
        """el => ({filled: el.type === 'checkbox' ? el.checked : String(el.value || '').trim().length > 0,
                   invalid: el.getAttribute('aria-invalid') === 'true'})""")
