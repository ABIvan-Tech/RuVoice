"""Sentence and beat chunking for Russian TTS synthesis."""

import re

RUSSIAN_PREPOSITIONS = {
    "в", "во", "на", "с", "со", "к", "ко", "из", "изо", "от", "ото",
    "до", "по", "под", "подо", "над", "надо", "при", "о", "об", "обо",
    "без", "безо", "для", "у", "через", "между", "сквозь", "из-за", "из-под",
    "а", "и", "но", "да", "или", "не", "ни",
}


def split_sentences_for_chatterbox(text: str) -> list[str]:
    """Group sentences into ~130-char chunks for Chatterbox."""
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    chunks = []
    buf = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(buf) + len(p) < 130:
            buf = (buf + " " + p).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks


def split_words_naturally(
    clean_sc: str,
    max_chars: int = 65,
    punct: str = ".",
) -> list[tuple[str, str]]:
    """Split a long clause at word boundaries without breaking mid-prepositional phrase."""
    words = clean_sc.split()
    chunks: list[tuple[str, str]] = []
    w_buf: list[str] = []

    for w in words:
        cand = (" ".join(w_buf + [w])).strip()
        if len(cand) <= max_chars:
            w_buf.append(w)
        else:
            if w_buf:
                last_w = re.sub(r"[^\wа-яА-ЯёЁ]", "", w_buf[-1]).lower()
                carry: list[str] = []
                if last_w in RUSSIAN_PREPOSITIONS and len(w_buf) > 1:
                    carry.append(w_buf.pop())
                    if w_buf:
                        prev_w = re.sub(r"[^\wа-яА-ЯёЁ]", "", w_buf[-1]).lower()
                        if prev_w in RUSSIAN_PREPOSITIONS and len(w_buf) > 1:
                            carry.insert(0, w_buf.pop())

                chunk_str = " ".join(w_buf).strip()
                if chunk_str:
                    chunks.append((chunk_str, ","))
                w_buf = carry + [w]
            else:
                w_buf = [w]

    if w_buf:
        chunks.append((" ".join(w_buf).strip(), punct))

    return chunks


def capitalize_beat(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    return text[0].upper() + text[1:]


def split_sentence_into_beats(sent: str, max_chars: int = 110) -> list[tuple[str, bool]]:
    """Split a sentence into (subclause, is_sentence_end) beats."""
    sent = sent.strip()
    if not sent:
        return []
    if len(sent) <= max_chars:
        return [(sent, True)]

    # 1. Try splitting on colons or semicolons.
    colon_parts = [p.strip() for p in re.split(r"(?<=[:;])\s+", sent) if p.strip()]
    if len(colon_parts) > 1:
        res: list[tuple[str, bool]] = []
        for idx, part in enumerate(colon_parts):
            is_last = idx == len(colon_parts) - 1
            sub = split_sentence_into_beats(part, max_chars)
            for s_text, s_end in sub:
                res.append((s_text, is_last and s_end))
        return res

    # 2. Try splitting on coordinate conjunctions with comma.
    conj_parts = [
        p.strip()
        for p in re.split(r"(?<=,)\s+(?=(?:а|но|да|где|когда|что|и)\b)", sent)
        if p.strip()
    ]
    if len(conj_parts) > 1:
        res = []
        cur: list[str] = []
        cur_len = 0
        for part in conj_parts:
            if cur and (cur_len + len(part) > max_chars):
                res.append((" ".join(cur), False))
                cur = [part]
                cur_len = len(part)
            else:
                cur.append(part)
                cur_len += len(part) + 1
        if cur:
            res.append((" ".join(cur), True))
        if len(res) > 1:
            return res

    # 3. Fallback: split by words without stranding Russian prepositions.
    word_parts = split_words_naturally(sent, max_chars=max_chars, punct="")
    if len(word_parts) > 1:
        return [
            (f"{chunk_text}{punct}" if punct else chunk_text, idx == len(word_parts) - 1)
            for idx, (chunk_text, punct) in enumerate(word_parts)
            if chunk_text
        ]

    return [(sent, True)]


def split_paragraphs_for_qwen(
    text: str,
    sent_pause: float = 0.45,
    clause_pause: float = 0.35,
    para_pause: float = 0.65,
    max_chars: int = 110,
) -> list[tuple[str, float]]:
    """Split text into dramatic beats with calibrated pauses between clauses/sentences/paragraphs."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    if not raw_paras:
        raw_paras = [text.strip()]

    all_chunks: list[tuple[str, float]] = []
    for p_idx, para in enumerate(raw_paras):
        is_last_p = p_idx == len(raw_paras) - 1
        sents = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", para) if s.strip()]
        for s_idx, s in enumerate(sents):
            is_last_s = s_idx == len(sents) - 1
            beats = split_sentence_into_beats(s, max_chars=max_chars)
            for b_idx, (beat_text, is_sent_end) in enumerate(beats):
                is_last_b = b_idx == len(beats) - 1
                cap_beat = capitalize_beat(beat_text)
                if is_last_b and is_sent_end:
                    pause = 0.0 if (is_last_p and is_last_s) else (para_pause if is_last_s else sent_pause)
                else:
                    pause = clause_pause
                all_chunks.append((cap_beat, pause))

    return all_chunks
