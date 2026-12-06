"""Optional delivery: Telegram and/or email. Credentials only from .env."""
from __future__ import annotations

import json
import logging
import os
import smtplib
from email.message import EmailMessage

import requests

from .schemas import ResearchReport

log = logging.getLogger("notify")


def short_text(r: ResearchReport) -> str:
    lines = [f"{'[MOCK] ' if r.mock_data else ''}Trading research {r.market} {r.generated_at[:10]}", r.market_summary[:300], ""]
    for p in r.picks:
        lines.append(f"{p.rank}. {p.symbol} {p.direction.value} entry {p.entry_low}-{p.entry_high} SL {p.stop_loss} "
                     f"T {','.join(str(t) for t in p.targets)} RR {p.risk_reward} conf {p.confidence_pct:.0f}%")
    if r.portfolio:
        lines += ["", "Portfolio: " + "; ".join(f"{a.symbol} {a.action.value}" for a in r.portfolio.actions)]
    flags = [f"{s.agent}:{s.status}" for s in r.agent_status if s.status != "ok"]
    if flags:
        lines += ["", "Flags: " + ", ".join(flags)]
    lines += ["", "Research only, not advice. Full report attached/in runs/."]
    return "\n".join(lines)


def send_telegram(text: str) -> bool:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        log.warning("Telegram not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")
        return False
    for i in range(0, len(text), 4000):
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json={"chat_id": chat, "text": text[i:i + 4000]}, timeout=20)
        r.raise_for_status()
    return True


def send_email(subject: str, body_md: str, report_json: str) -> bool:
    e = os.environ
    if not all(e.get(k) for k in ("SMTP_HOST", "EMAIL_FROM", "EMAIL_TO")):
        log.warning("Email not configured (SMTP_HOST / EMAIL_FROM / EMAIL_TO)")
        return False
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, e["EMAIL_FROM"], e["EMAIL_TO"]
    msg.set_content(body_md)
    msg.add_attachment(report_json.encode(), maintype="application", subtype="json", filename="report.json")
    with smtplib.SMTP(e["SMTP_HOST"], int(e.get("SMTP_PORT", 587)), timeout=30) as s:
        s.starttls()
        if e.get("SMTP_USER"):
            s.login(e["SMTP_USER"], e.get("SMTP_PASSWORD", ""))
        s.send_message(msg)
    return True


def notify(r: ResearchReport, md: str, telegram: bool, email: bool) -> None:
    try:
        if telegram:
            send_telegram(short_text(r))
        if email:
            send_email(f"Trading research {r.market} {r.generated_at[:10]}", md, json.dumps(r.model_dump(mode="json"), indent=2))
    except Exception as ex:  # delivery must never lose the report
        log.error("notification failed: %s", ex)
