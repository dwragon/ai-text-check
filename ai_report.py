#!/usr/bin/env python
"""Локальный отчёт: где в тексте похоже на ИИ. Модель: desklib/ai-text-detector-v1.01.

Использование:
    python ai_report.py статья.txt            # -> статья.report.html
    python ai_report.py статья.txt --skip-quotes
    python ai_report.py статья.docx           # нужен пакет python-docx
Всё считается локально; после первой загрузки модели сеть не используется.
"""
import argparse
import html
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # после установки модель берётся только из кэша
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

MODEL_ID = "desklib/ai-text-detector-v1.01"
MAX_LEN = 768
THRESHOLD = 0.5

# сокращения, после которых точка НЕ заканчивает предложение (типично для юр. текста)
ABBR = ["ст", "стст", "п", "пп", "ч", "чч", "г", "гг", "т", "д", "е", "п", "др", "см", "напр",
        "им", "ред", "изд", "абз", "подп", "пр", "руб", "тыс", "млн", "млрд", "стр", "с", "N",
        "№", "вып", "т.д", "т.п", "т.е", "ФЗ", "РФ", "гл", "разд", "Т", "Ф", "И", "О", "А"]


class DesklibAIDetectionModel(PreTrainedModel):
    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()  # transformers>=5 требует post_init (в 4.x тоже работает)

    def forward(self, input_ids, attention_mask=None):
        out = self.model(input_ids, attention_mask=attention_mask)[0]
        mask = attention_mask.unsqueeze(-1).expand(out.size()).float()
        pooled = (out * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)
        return self.classifier(pooled)


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".docx":
        try:
            import docx  # python-docx
        except ImportError:
            sys.exit("Для .docx выполните: pip install python-docx")
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    sys.exit("Не удалось прочитать файл (нужна кодировка UTF-8 или CP1251).")


def split_sentences(par: str):
    """Грубое деление на предложения с защитой сокращений вида 'ст. 15', 'т.е.'."""
    s = par
    for a in sorted(set(ABBR), key=len, reverse=True):
        s = re.sub(rf"(?<![\w]){re.escape(a)}\.(?=\s|\d)", a + "\u0000", s)
    s = re.sub(r"(?<=\d)\.(?=\d)", "\u0000", s)  # 1.2.3, 12.05.2020
    parts = re.split(r"(?<=[.!?…])[\"»”)]*\s+(?=[А-ЯЁA-Z«\"“(\d\[])", s)
    return [p.replace("\u0000", ".").strip() for p in parts if p.strip()]


def is_quote(sentence: str) -> bool:
    t = sentence.strip()
    return bool(re.fullmatch(r"[«“\"].+[»”\"][.!?…]?\s*(\[\d+.*\]|\(.*\))?", t, flags=re.S))


BIBLIO = re.compile(r"(//|https?://|\bURL\b|\bISBN\b|\bdoi\b|\bС\.\s*\d|[–—-]\s*М\.|[–—-]\s*СПб|\bPress\b|\bJournal\b|\d{4}\.\s*[–—-]\s*\d+\s*с)", re.I)
LIST_ITEM = re.compile(r"^\s*([-–—•*▪]|\d+[.)]|[а-яa-z][.)])\s+")


def skip_reason(par: str, s: str, a) -> str | None:
    """Почему предложение не стоит оценивать (структура, а не проза)."""
    t = s.strip()
    words = len(t.split())
    if a.skip_quotes and is_quote(t):
        return "цитата"
    if a.no_filter:
        return None
    if BIBLIO.search(t):
        return "библиография/ссылка"
    if LIST_ITEM.match(par) and words < 25:
        return "пункт списка"
    if t.endswith(":") and words < 25:
        return "подводка к списку"
    if not re.search(r"[.!?…»)\"]$", t) and words < 15:
        return "заголовок"
    if sum(ch.isdigit() for ch in t) / max(len(t), 1) > 0.15:
        return "много цифр/реквизитов"
    for rx in a.skip_pattern:
        if re.search(rx, t):
            return "ваш шаблон"
    return None


@torch.no_grad()
def score(texts, tok, model, device, batch=8):
    res = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=MAX_LEN,
                  return_tensors="pt").to(device)
        res += torch.sigmoid(model(enc["input_ids"], enc["attention_mask"]).squeeze(-1)).view(-1).tolist()
    return res


def color(p, thr):
    if p < thr:
        return "transparent"
    a = 0.15 + 0.6 * min(1.0, (p - thr) / max(1 - thr, 1e-6))
    return f"rgba(220,38,38,{a:.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--skip-quotes", action="store_true",
                    help="не оценивать предложения целиком в кавычках «…»")
    ap.add_argument("--no-filter", action="store_true",
                    help="отключить фильтр заголовков, списков, библиографии, реквизитов")
    ap.add_argument("--skip-pattern", action="append", default=[], metavar="REGEX",
                    help="не оценивать предложения, где встречается регулярное выражение (можно повторять)")
    ap.add_argument("--window", type=int, default=3,
                    help="сколько подряд идущих предложений оценивать вместе (3 надёжнее, чем 1)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD,
                    help="порог пометки как ИИ (повышайте после калибровки на своих текстах)")
    ap.add_argument("--min-words", type=int, default=15,
                    help="абзацы с меньшим числом оцениваемых слов пропускаются")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    thr = a.threshold

    path = Path(a.file)
    text = read_text(path)
    device = "cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu"

    print(f"Загрузка модели ({device})...", file=sys.stderr)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = DesklibAIDetectionModel.from_pretrained(MODEL_ID).to(device).eval()

    pars = [p.strip() for p in re.split(r"\r?\n", text) if p.strip()]
    # items: [par_idx, sentence, reason|None]
    items = []
    for pi, par in enumerate(pars):
        for s in split_sentences(par):
            items.append([pi, s, skip_reason(par, s, a)])

    # окна из подряд идущих оцениваемых предложений внутри абзаца
    windows = []  # (список индексов в items)
    for pi in range(len(pars)):
        idx = [i for i, it in enumerate(items) if it[0] == pi and it[2] is None]
        if sum(len(items[i][1].split()) for i in idx) < a.min_words:
            for i in idx:
                items[i][2] = "слишком короткий фрагмент"
            continue
        w = max(1, min(a.window, len(idx)))
        for j in range(0, len(idx) - w + 1):
            windows.append(idx[j:j + w])
    wp = score([" ".join(items[i][1] for i in w) for w in windows], tok, model, device)
    acc = {}
    for w, p in zip(windows, wp):
        for i in w:
            acc.setdefault(i, []).append(p)
    sent_p = [sum(acc[i]) / len(acc[i]) if i in acc else None for i in range(len(items))]

    # оценка абзацев: по тексту только оцениваемых предложений
    par_p = {}
    for pi in range(len(pars)):
        idx = [i for i, it in enumerate(items) if it[0] == pi and sent_p[i] is not None]
        if idx and sum(len(items[i][1].split()) for i in idx) >= 40:
            par_p[pi] = score([" ".join(items[i][1] for i in idx)], tok, model, device)[0]

    wc = lambda i: len(items[i][1].split())
    scored_i = [i for i, p in enumerate(sent_p) if p is not None]
    ai_i = [i for i in scored_i if sent_p[i] >= thr]
    words_total = sum(wc(i) for i in scored_i)
    words_ai = sum(wc(i) for i in ai_i)
    mean_w = sum(sent_p[i] * wc(i) for i in scored_i) / max(words_total, 1)
    skipped = len(items) - len(scored_i)

    summary = (
        f"Оценено предложений: {len(scored_i)} (пропущено как структура/цитаты: {skipped}). "
        f"Выше порога {thr:.2f}: {len(ai_i)} предложений = "
        f"{100 * words_ai / max(words_total, 1):.0f}% оцениваемых слов. "
        f"Средняя вероятность (по словам): {100 * mean_w:.0f}%."
    )
    print(summary)

    body, cur = [], -1
    for i, (pi, s, why) in enumerate(items):
        if pi != cur:
            if cur != -1:
                body.append("</p>")
            cur = pi
            pp = par_p.get(pi)
            tag = (f'<span class="pp" style="background:{color(pp, thr)}">абзац: {100 * pp:.0f}%</span>'
                   if pp is not None else "")
            body.append(f"<p>{tag} ")
        e = html.escape(s)
        if sent_p[i] is not None:
            body.append(f'<span class="s" style="background:{color(sent_p[i], thr)}" '
                        f'title="вероятность ИИ: {100 * sent_p[i]:.0f}%">{e}</span> ')
        else:
            body.append(f'<span class="q" title="не оценивалось: {html.escape(why or "")}">{e}</span> ')
    body.append("</p>")

    doc = f"""<!doctype html><meta charset="utf-8"><title>Отчёт: {html.escape(path.name)}</title>
<style>
body{{font:16px/1.6 Georgia,serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#111}}
.box{{background:#f3f4f6;border-radius:8px;padding:.8rem 1rem;margin-bottom:1.5rem;font:14px/1.5 system-ui,sans-serif}}
.s{{border-radius:3px;padding:1px 0}} .q{{color:#9ca3af;font-style:italic}}
.pp{{font:11px system-ui,sans-serif;border:1px solid #d1d5db;border-radius:4px;padding:0 4px;margin-right:4px}}
</style>
<div class="box"><b>{html.escape(path.name)}</b><br>{html.escape(summary)}<br>
Красный фон — похоже на ИИ (темнее = увереннее; оценка по окну из {a.window} предложений).
Серый курсив — не оценивалось (причина во всплывающей подсказке).
Это статистическая оценка, а не доказательство авторства.</div>
{''.join(body)}"""
    out = Path(a.out) if a.out else path.with_suffix(".report.html")
    out.write_text(doc, encoding="utf-8")
    print(f"Отчёт: {out}")


if __name__ == "__main__":
    main()
