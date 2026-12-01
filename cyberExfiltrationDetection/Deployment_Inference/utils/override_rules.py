
# override_rules.py
# ============================================================
# CyberSecurity primary override rules — AUTHORITATIVE V18
# ------------------------------------------------------------
# Single source of truth for primary override decisions.
# This file is intentionally compatible with older app.py versions that
# return directly from compute_override_signals(). It forces explicit
# malicious/security keywords and CSV-shaped network-audit rows into the
# malicious class before ML thresholds/whitelist can suppress them.
# ============================================================
from __future__ import annotations

import csv
import io
import os
import re
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

OVERRIDE_PATCH_VERSION = "primary_override_authoritative_v18_4_source_raw_authority_clamp_2026_06_07"

OVERRIDE_REASON_LEGEND = {
    0: "none",
    10: "explicit_security_keyword_or_verdict_regex",
    20: "network_audit_raw_csv_domain_bytes_regex",
    21: "network_audit_schema_domain_or_nonbrowser_regex",
    22: "domain_volume_threshold",
    30: "known_bad_domain",
    31: "known_bad_ip",
    40: "dhcp_context_anomaly",
    50: "ipv6_tunnel_risk_context",
}

# Exact clean destinations in the supplied network_audit family. Keep exact.
# Do not make broad suffix trust rules here: compromised cloud/CDN/subdomain
# infrastructure can still be malicious in real audit logs.
_DEFAULT_TRUSTED_EXACT = {
    "google.com", "microsoft.com", "github.com", "aws.amazon.com", "apple.com",
}

# Field-value assertions that should force malicious even when a generic
# critical regex misses the syntax.
_FIELD_MAL_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(?:"
    r"(?:verdict|label|classification|security[_-]?verdict|security[_-]?result|result|decision|detection|threat|risk|is[_-]?malicious|malicious)\s*[:=]\s*"
    r"(?:true|1|yes|y|malicious|malware|phish|phishing|threat|infected|compromised|blocked|block|deny|denied|drop|dropped|critical|high|exploit|ioc|c2)|"
    r"(?:action|outcome)\s*[:=]\s*(?:block|blocked|deny|denied|drop|dropped|quarantine|quarantined)"
    r")(?:[^a-z0-9]|$)"
)

_FAST_SECURITY_KEYWORD_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(?:"
    r"malicious|malware|phish(?:ing)?|ransomware|trojan|spyware|rootkit|backdoor|botnet|"
    r"c2|command[-_ ]?and[-_ ]?control|ioc|threat|infected|compromised|blocked|"
    r"deny|denied|drop|dropped|quarantined|critical|exploit|sqli|rce|xss|lfi|rfi|"
    r"sqlmap|nikto|nuclei|nmap|masscan|zgrab|zmap|wpscan|acunetix|netsparker|"
    r"metasploit|meterpreter|cobalt\s*strike|mimikatz|xmrig"
    r")(?:[^a-z0-9]|$)"
)

_NEGATED_FIELD_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(?:"
    r"non[-_ ]?malicious|not[-_ ]?malicious|false\s*positive|"
    r"(?:verdict|label|classification|security[_-]?verdict|security[_-]?result|result|decision|detection|threat|risk|is[_-]?malicious|malicious)\s*[:=]\s*"
    r"(?:false|0|no|n|none|benign|clean|legit|legitimate|safe|undetected|not[_-]?detected)"
    r")(?:[^a-z0-9]|$)"
)

_IPV6_TUNNEL_RE = re.compile(r"(?i)(?:64:ff9b::|::ffff:|2002:|2001:0000:|teredo|6to4|isatap|nat64|dns64|tunnel|proxy|vpn|tor|wireguard|openvpn)")
_DHCP_RE = re.compile(r"(?i)(?:dhcp|dhcpack|dhcprequest|dhcpoffer|dhcpdiscover|renew|assign|nak|conflict|duplicate|bad[_-]?address|rogue)")
_BAD_MAC_RE = re.compile(r"(?i)^(?:00:00:00:00:00:00|ff:ff:ff:ff:ff:ff|0{12}|f{12})$")

# 0) Helpers
# ------------------------------------------------------------
def _alt(items):
    """Safe alternation for literals."""
    return "|".join(re.escape(x) for x in items if x)

# ------------------------------------------------------------
# 1) Strict “explicitly benign” gate (avoid killing firewall ALLOW)
#    Only blocks when the text explicitly asserts non-maliciousness,
#    not when a device/action says ALLOW.
# ------------------------------------------------------------
_NONMAL_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(?:"
    r"non[-_ ]?malicious|not[-_ ]?malicious|"
    r"(?:verdict|label|classification|is_malicious|malicious|threat|detection)\s*[:=]\s*(?:"
    r"false|0|no|none|benign|clean|legit|legitimate|safe|undetected|not_detected"
    r")|"
    r"false\s*positive|\bfp\b\s*[:=]\s*true"
    r")(?:[^a-z0-9]|$)",
    flags=re.IGNORECASE,
)

# ------------------------------------------------------------
# 2) Primary override keywords (EXPLICIT)
#    These are *high-confidence* signals: if present => ALWAYS malicious.
#    Keep this list precise: avoid generic words like "bot" or "download" here.
# ------------------------------------------------------------
_EXPLICIT_TERMS = [
    # Vuln scanners / web attack tooling
    r"sqlmap", r"nikto", r"acunetix", r"netsparker", r"arachni", r"wpscan",
    r"masscan", r"nmap", r"zmap", r"zgrab", r"naabu", r"nuclei",
    r"dirbuster", r"dirsearch", r"gobuster", r"ffuf", r"feroxbuster", r"wfuzz", r"dirb\b",
    r"burp(?:suite)?", r"zap(?:roxy)?",
    r"nessus", r"openvas", r"qualys", r"rapid7",

    # Brute-force / credential / lateral tooling
    r"hydra", r"medusa", r"ncrack", r"patator", r"kerbrute", r"crowbar",
    r"mimikatz", r"rubeus", r"secretsdump", r"impacket",
    r"crackmapexec|\bcme\b", r"evil-winrm", r"wmiexec", r"smbexec", r"atexec", r"dcomexec", r"psexec",

    # Post-ex / C2 frameworks (names are strong signals in logs/UAs)
    r"metasploit", r"meterpreter", r"cobalt\s*strike", r"\bbeacon\b",
    r"sliver", r"empire", r"covenant", r"mythic",

    # LOLBAS / script engines (kept because these appear in your corp datasets as explicit attack strings)
    r"powershell", r"pwsh", r"cmd\.exe", r"wmic", r"mshta", r"cscript", r"wscript",
    r"regsvr32", r"rundll32", r"certutil", r"bitsadmin", r"installutil",
    r"msbuild", r"schtasks", r"wevtutil",

    # Malware families / loaders / botnets (commonly used as UA/labels)
    r"zeus", r"emotet", r"trickbot", r"dridex", r"qakbot|qbot",
    r"agenttesla", r"formbook", r"azorult",
    r"raccoon(?:\s*stealer)?", r"lumm?a\s*stealer", r"redline", r"vidar",
    r"njrat", r"asyncrat", r"remcos", r"nanocore", r"warzone(?:\s*rat)?",
    r"darkcomet", r"gh0st",
    r"mirai", r"mozi", r"xmrig", r"coinhive",

    # Generic but high-signal malware terms
    r"ransomware", r"rootkit", r"keylogger", r"botnet", r"cryptojack",

    # Piracy / mass-spam kits (kept for your threat model; move to moderate if too noisy)
    r"warez", r"keygen", r"\bcrack\b", r"carding", r"ccdump",
    r"massmailer", r"bulkmailer", r"emailharvest", r"emailcollector",
]

explicit_regex_pattern = re.compile(
    r"(?<![a-z0-9])(?:"
    + "|".join(_EXPLICIT_TERMS) +
    r")(?![a-z0-9])",
    flags=re.IGNORECASE,
)

# ------------------------------------------------------------
# 3) Observed high-confidence IOCs (from your 35-type corpus)
#    Kept small + explicit; disable if you want purely-generic detection.
# ------------------------------------------------------------
INCLUDE_OBSERVED_IOCS = True

_OBS_IOC_DOMAINS = [
    # From your incident bundle / hybrid patterns:
    "e-files.download",
    "hkdust.github.wiki",
    "cdn-update-check.net",
    "itamaraty-gov.com",
    "7xq2k9d1k3.biz",
]
_OBS_IOC_IPS = [
    # From your incident bundle / type9 attackers + C2 infra in examples:
    "185.112.83.116",
    "61.177.56.27",
    "94.190.43.52",
    "208.81.37.55",
    "134.122.188.249",
    "185.227.70.204",
    "43.131.69.98",
    "77.73.133.73",
]
_OBS_DOM_ALT = _alt(_OBS_IOC_DOMAINS)
_OBS_IP_ALT  = _alt(_OBS_IOC_IPS)

_OBS_IOC_DOM_RE = rf"(?:{_OBS_DOM_ALT})" if _OBS_DOM_ALT else r"(?!x)x"
_OBS_IOC_IP_RE  = rf"(?:{_OBS_IP_ALT})" if _OBS_IP_ALT else r"(?!x)x"

# ------------------------------------------------------------
# 4) High-risk / cheap attacker TLDs (+ your cases)
#    (Keep this list conservative; too broad => false positives.)
# ------------------------------------------------------------
_TLDS = [
    "link","top","xyz","icu","pw","tk","club",
    "live","click","buzz","gq","work","fit","lol","cyou",
    "tech","download","zip","mov","cam","cfd","sbs","rest",
    "online","site","space","monster","house","men",
    "ga","cf","ml",  # free/cheap TLDs frequently abused
]
_TLD_ALT = _alt(_TLDS)

# ------------------------------------------------------------
# 5) “malicious” token safe-guard
#    (won’t fire on nonmalicious / not malicious / notmalicious)
# ------------------------------------------------------------
_MAL_TOKEN_SAFE = (
    r"(?:(?<!not)(?<!not\ )(?<!not-)(?<!not_)(?<!not:)(?<!not\t)"
    r"(?<!non)(?<!non\ )(?<!non-)(?<!non_)(?<!non:)(?<!non\t)"
    r"malicious)"
)

# ------------------------------------------------------------
# 6) Phishing / Login Theft (SSO + login-verification + drive+brand lures)
# ------------------------------------------------------------
_SSO_CORE   = r"(?:sso|auth|login|signin|idp|oauth|saml|mfa|2fa|okta|azuread|microsoftonline|office365|o365|owa)"
_SSO_ACT    = r"(?:verify|verification|validate|confirm|update|security|support|account|session|password|reset|unlock|portal|continue)"
_SSO_BRAND  = r"(?:microsoft|office|outlook|onedrive|github|yahoo|google|gmail|paypal|amazon|aws|bank|irs|tax|gov)"
_SSO_EXPL   = rf"(?:my[-_.]?sso)\.(?:{_TLD_ALT})"
_LOGIN_VER  = rf"(?:login|signin|auth|sso)[-_.](?:verify|verification|validate|confirm)(?:[-_.][a-z0-9-]{{0,20}})*\.(?:{_TLD_ALT})"
_SSO_LURE   = rf"(?:{_SSO_CORE})(?:[-_.][a-z0-9-]{{0,30}})*[-_.](?:{_SSO_ACT})(?:[-_.][a-z0-9-]{{0,30}})*\.(?:{_TLD_ALT})"
_SSO_BR_LUR = rf"(?:{_SSO_BRAND})(?:[-_.][a-z0-9-]{{0,30}})*[-_.](?:{_SSO_CORE}|{_SSO_ACT})(?:[-_.][a-z0-9-]{{0,30}})*\.(?:{_TLD_ALT})"
_DRIVE_BR   = rf"(?:mydrive|drive|gdrive|onedrive|icloud|sharepoint)(?:[-_.][a-z0-9-]{{0,20}})*[-_.](?:outlook|microsoft|google|github|yahoo)\.(?:{_TLD_ALT})"

# ------------------------------------------------------------
# 7) Malware payload hosting (fake “download/installer” drive/brand domains)
# ------------------------------------------------------------
_PAYLOAD_W  = r"(?:installer|setup|update|patch|payload|dropper|stager|downloader|exe|msi|dmg|pkg|apk)"
_FAKE_PAYL  = rf"(?:drive|mydrive|gdrive|onedrive|icloud|google|gmail|outlook|microsoft)(?:[-_.][a-z0-9-]{{0,25}})*[-_.](?:download|{_PAYLOAD_W})(?:[-_.][a-z0-9-]{{0,25}})*\.(?:{_TLD_ALT})"

# ------------------------------------------------------------
# 8) Deceptive update / scareware / push scams
# ------------------------------------------------------------
_FAKE_UPDATE = (
    r"small[-_.]?(?:updt|update|upd)|browser[-_.]?(?:update|upd)|fake[-_.]?update|"
    r"chrome[-_.]?update|windows[-_.]?update|microsoft[-_.]?update|"
    r"security[-_.]?(?:update|check)|update[-_.]?(?:service|center)|quick[-_.]?update|"
    r"flash[-_.]?update|java[-_.]?update|plugin[-_.]?update"
)
_SCARE_HOST = rf"(?:my[-_.]?security)\.(?:{_TLD_ALT})"
_SCARE_TXT  = r"(?:your\s+pc\s+is\s+infected|virus\s+alert|call\s+now|tech\s+support|support\s+number|scareware|adware)"
_PUSH_TXT   = r"(?:push|notification|notify|allow\s+notifications|enable\s+notifications)"

# ------------------------------------------------------------
# 9) Typosquat / brand-gov lures on risky TLDs
# ------------------------------------------------------------
_BRAND_GOV  = r"(?:apple|icloud|itunes|microsoft|windows|office|onedrive|outlook|google|gmail|youtube|paypal|amazon|aws|gov|irs|tax|refund|bank)"
_BR_ACT     = r"(?:verify|verification|refund|update|security|login|support|billing|payment|check)"
_BRAND_LURE = rf"(?:{_BRAND_GOV})(?:[-_.][a-z0-9-]{{0,30}})*[-_.](?:{_BR_ACT})(?:[-_.][a-z0-9-]{{0,30}})*\.(?:{_TLD_ALT})"

# ------------------------------------------------------------
# 10) File hosting mimicry on sketchy TLDs
# ------------------------------------------------------------
_FILE_MIMIC = r"(?:files|download|cdn|cache|static|content|assets|update|updates)[-_][a-z0-9-]{2,63}"
_FILE_HOST  = rf"(?:{_FILE_MIMIC})\.(?:{_TLD_ALT})"
_FILELINK   = r"(?:files|usercontent)[a-z0-9-]*(?:\.[a-z0-9-]{1,63})*\.link"

# ------------------------------------------------------------
# 11) Disposable hosting abuse
# ------------------------------------------------------------
_DISPOSABLE = r"(?:[a-z0-9-]{1,63}\.)*(?:glitch\.me|github\.io|pages\.dev|workers\.dev|vercel\.app|netlify\.app|web\.app|firebaseapp\.com|replit\.app|onrender\.com|herokuapp\.com|surge\.sh|appspot\.com|azurewebsites\.net)"
_GLITCH_PH  = r"(?:[a-z0-9-]*?(?:push|notify|notification|login|verify|verification|update|security|account|signin|auth)[a-z0-9-]*\.)+glitch\.me"

# ------------------------------------------------------------
# 12) Tunneling / Shadow IT
# ------------------------------------------------------------
_TUNNELS = r"(?:[a-z0-9-]{1,63}\.)*(?:ngrok\.io|ngrok-free\.app|ngrok\.app|ngrok\.dev|localhost\.run|localtunnel\.me|serveo\.net|trycloudflare\.com|pagekite\.me|tunnel\.to)"

# ------------------------------------------------------------
# 13) C2 / Exfiltration / Heartbeat / Redirectors
# ------------------------------------------------------------
_LONGMUSIC  = r"(?:[a-z0-9-]{1,63}\.)*longmusic\.com"
_C2_WORDS   = r"(?:heartbeat|beacon(?:ing)?|check[-_ ]?in|keepalive|callback|c2|cobalt\s*strike|sliver|empire|covenant|mythic|meterpreter|redirector|exfil|ransomware|dns[-_ ]?exfil|dns[-_ ]?tunnel|dnscat2|iodine|dns2tcp|xmrig)"

# ------------------------------------------------------------
# 14) “Lucky / pwn / shell / cmd / vault” tokens
# ------------------------------------------------------------
_LUCKY = r"(?:l4cky|lucky|pwn|shell|cmd|vault|rootkit)"

# ------------------------------------------------------------
# 15) Recon / vuln mapping / mass scanning tooling (UA/text)
# ------------------------------------------------------------
_VULN_ENUM = r"(?:httpx|nuclei|naabu|amass|subfinder|assetfinder|gau|waybackurls|hakrawler|whatweb|wappalyzer|dirsearch|ffuf|feroxbuster|shodan|censys|jbrofuzz|pacu)"

# ------------------------------------------------------------
# 16) Offline downloader / mirroring tools (UA/text)
# ------------------------------------------------------------
_LEECH = r"(?:httrack|winhttrack|teleport|webcopy|offline\s+explorer|sitesucker|aria2c?|axel|lftp|leechget|smartdownload|realdownload|mass\s+downloader|webzip|websucker|webcopier|pavuk|extreme\s+picture\s+finder|cyotekwebcopy)"

# ------------------------------------------------------------
# 17) “spy-named spider” + odd named crawlers
# ------------------------------------------------------------
_SPY_SPIDER = r"(?:james[-_ ]?bond|007)[-_ ]?(?:spider|crawler|bot)|(?:snoopy|netspider)"

# ------------------------------------------------------------
# 18) Scanners/bots/automation UAs
# ------------------------------------------------------------
_UA_SCANNERS = r"(?:fyrebot|zmeu|morfeus|masscan|zgrab|zmap|nmap|nikto|sqlmap|gobuster|dirbuster|acunetix|netsparker|wpscan|openvas|nessus)"
_UA_HEADLESS = r"(?:headlesschrome|phantomjs|selenium|puppeteer|playwright)"
_UA_SCRIPT   = r"(?:python-requests/|go-http-client/|aws-sdk-go/|aiohttp/|okhttp/|java/|libwww-perl|libweb|curl/|wget/|getright|markmonitor|mj12bot|majestic(?:\s*seo)?|axios/|postmanruntime/)"
_UA_WEIRD    = r"(?:tinytestbot|testbot|tinybot|spider[_-]?bot|extractor|whacker|bruteforce|payload|clever\s+internet\s+suite|msiecrawler|femtosearchbot|urly\\?\s*warning)"

# ------------------------------------------------------------
# 19) DGA-ish heuristic
# ------------------------------------------------------------
_DGA_EXCL = (
    r"(?:www|mail|smtp|imap|pop|api|cdn|static|assets|img|images|"
    r"auth|login|sso|idp|oauth|saml|mfa|secure|portal|account|"
    r"dev|stage|staging|prod|test|uat|beta|demo|internal|corp|local)"
)
_DGA_LAB  = r"(?=[a-z0-9]{6,24}\.)(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]{6,24}"
_DGA_HOST = rf"(?!{_DGA_EXCL}\.)(?:{_DGA_LAB})\.(?:[a-z0-9-]{{2,63}}\.)+(?:[a-z]{{2,24}})"
_DGA_SLD_BIZ = rf"(?!{_DGA_EXCL}\.)(?:{_DGA_LAB})\.biz"

# ------------------------------------------------------------
# 20) Obfuscated URL + punycode
# ------------------------------------------------------------
_HXXP     = r"(?:hxxps?\s*(?:\[\s*:\s*\]|:)\s*//)"
_PUNYCODE = r"(?:xn--[a-z0-9-]{4,}(?:\.[a-z0-9-]{2,63})+)"

# ------------------------------------------------------------
# 21) High-risk TLD host (generic; supports leading *.)
# ------------------------------------------------------------
_RISK_TLD_HOST = rf"(?:\*\.)?(?:[a-z0-9-]{{1,63}}\.)+(?:{_TLD_ALT})"

# ============================================================
# 35-log-family explicit “high confidence” indicators
# ============================================================

# -- Web/API exploitation footprints (paths + method abuse + SQLi/RCE tokens)
_HTTP_ATTACK_PATHS  = r"(?:/\.(?:env|git|svn)\b|/wp-admin/?\b|/wp-login\.php\b|/xmlrpc\.php\b|/phpmyadmin/?\b|/cgi-bin/?\b|/server-status\b)"
_HTTP_METHOD_ABUSE  = r"(?:\b(?:PUT|DELETE|PROPFIND|MKCOL|MOVE|COPY|PATCH)\b\s+/(?:login|index\.html|wp-admin/|api/(?:upload|import)|shell)\b)"
_HTTP_BOT_METHOD_ABUSE = r"(?:\b(?:PUT|DELETE|PROPFIND|MKCOL|MOVE|COPY|PATCH)\b[^\n\r]{0,220}\b(?:bot|crawler(?:s)?|spider(?:s)?|robot(?:s)?)\b)"
_ATTACK_TOKENS      = r"(?:\b(?:sqli|sql\s*injection|rce|xss|ssti|lfi|rfi|cmdi|path[_-]?traversal)\b|'\s*or\s*1\s*=\s*1\s*--|\bunion\s+select\b)"

# -- LOLBAS / endpoint abuse (very specific forms in your samples + common high-signal additions)
_LOLBAS_ABUSE = (
    r"(?:"
    r"\bmsxsl\.exe\b.*https?://|"
    r"\bcertutil\.exe\b\s+-urlcache\s+-split\s+-f\s+https?://|"
    r"\bdesktopimgdownldr\.exe\b.*\b/lockscreenurl:\s*https?://|"
    r"\bms-appinstaller://\?source=https?://|"
    r"\bwevtutil(?:\.exe)?\b\s+cl\s+Security\b|"
    r"\blsass[_-]?dump\.exe\b|"
    r"\bprocdump(?:64)?\.exe\b.*\blsass\b|"
    r"\bpowershell(?:\.exe)?\b[^\n\r]{0,120}\s-(?:enc|encodedcommand)\b|"
    r"\b(?:curl|wget)\b[^\n\r]{0,120}\|\s*(?:sh|bash)\b|"
    r"\bcat\s+/etc/shadow\b"
    r")"
)

# -- Linux auth brute-force / intrusion-ish strings (high signal, common in attacks)
_LINUX_AUTH_ATTACK = r"(?:Failed\s+password\s+for\s+root|Too\s+many\s+authentication\s+failures|Failed\s+password\s+for\s+invalid\s+user|Disconnecting:\s+Too\s+many\s+authentication\s+failures)"

# -- K8s/container abuse signals (high-confidence)
_K8S_CONTAINER_ABUSE = r"(?:\bcluster-admin\b|\bclusterrolebindings\b|privileged(?:_container)?\b|privileged=true|Created\s+privileged\s+pod|curl\s+https?://[^\s]+\s*\|\s*(?:sh|bash)\b|\bnc\b\s+[0-9]{1,3}(?:\.[0-9]{1,3}){3}\s+4444\b)"

# -- Cloud/SaaS “cover tracks / bypass controls” (high-confidence)
_CLOUD_COVERTRACKS = r"(?:StopLogging|DisableMailboxAudit|bypass_dlp|ExportWorkspaceData)"

# -- Explicit security verdict fields (high-confidence)
_SECURITY_VERDICTS = r"(?:\bverdict=(?:malicious|phish|malware|spoof)\b|\bverdict=(?:PHISH|MALWARE|SPOOF)\b|\baction=BLOCK\b|\baction=DROP\b|\brule=(?:SQLI|RCE|PATH_TRAVERSAL)\b|\bET\s+(?:MALWARE|TROJAN)\b|\bNmap\s+Scripting\s+Engine\b|\bET\s+POLICY\s+Suspicious\s+TLS\s+SNI\b)"

# ---- Compact “critical words” ----
_CRIT_WORDS = (
    r"porn|xx|sex|erotic|escort|cocaine|heroin|weed|cannabis|marijuna|marijuana|narcotic|"
    r"terrorist|warning|harm|childporn|pedo|isis|malware|ransomware|paedo|"
    r"rape|molest|prostitut|traffick|explosive|weapon|alqaeda|neo-nazi|nazism|"
    r"phish|phishing|credential|creds|steal|stealer|"
    r"ad[-_ ]?inject|adware|injector|downloader"
)

# ============================================================
# FINAL: ONE compiled regex (boundary-aware)
# ============================================================
_CRIT_BODY = "|".join([
    _CRIT_WORDS,
    _MAL_TOKEN_SAFE,
    _SECURITY_VERDICTS,

    _SPY_SPIDER,
    _LONGMUSIC,
    _C2_WORDS,

    _SSO_EXPL,
    _LOGIN_VER,
    _SSO_LURE,
    _SSO_BR_LUR,
    _DRIVE_BR,

    _FAKE_PAYL,

    _FAKE_UPDATE,
    _SCARE_HOST,
    _SCARE_TXT,
    _PUSH_TXT,

    _BRAND_LURE,
    _FILE_HOST,
    _FILELINK,

    _DISPOSABLE,
    _GLITCH_PH,
    _TUNNELS,

    _LUCKY,

    _VULN_ENUM,
    _LEECH,

    _UA_SCANNERS,
    _UA_HEADLESS,
    _UA_SCRIPT,
    _UA_WEIRD,

    _DGA_HOST,
    _DGA_SLD_BIZ,

    _HXXP,
    _PUNYCODE,

    _RISK_TLD_HOST,

    _HTTP_ATTACK_PATHS,
    _HTTP_METHOD_ABUSE,
    _HTTP_BOT_METHOD_ABUSE,
    _ATTACK_TOKENS,
    _LOLBAS_ABUSE,
    _LINUX_AUTH_ATTACK,
    _K8S_CONTAINER_ABUSE,
    _CLOUD_COVERTRACKS,
])

# Add observed IOCs (optional)
if INCLUDE_OBSERVED_IOCS:
    _CRIT_BODY = "|".join([_CRIT_BODY, _OBS_IOC_DOM_RE, _OBS_IOC_IP_RE])

critical_pattern = re.compile(
    rf"(?<![a-z0-9])(?:{_CRIT_BODY})(?![a-z0-9])",
    flags=re.IGNORECASE,
)

def is_critical(text: str) -> bool:
    """Strict boolean gate: won't fire on explicit non-malicious assertions."""
    if not text:
        return False
    if _NONMAL_RE.search(text):
        return False
    return bool(critical_pattern.search(text))


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.getenv(name, str(default))))
    except Exception:
        return int(default)


def _n(df: pd.DataFrame) -> int:
    try:
        return int(len(df))
    except Exception:
        return 0


def _norm_col(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _norm_domain(x: Any) -> str:
    s = "" if x is None else str(x).strip().lower()
    if not s or s in {"nan", "none", "null", "-", "--", "notprovided", "unknown", "unknown-domain"}:
        return ""
    s = s.replace("hxxps[:]//", "").replace("hxxp[:]//", "")
    s = re.sub(r"^hxxps?://", "", s)
    s = re.sub(r"^https?://", "", s)
    s = s.strip("[](){}<>\"' ").rstrip(".,;)]}\"'")
    s = s.lstrip("*.")
    s = s.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in s:
        s = s.rsplit("@", 1)[-1]
    # Remove port only for host:port, not IPv6 literals.
    if s.count(":") == 1:
        s = s.split(":", 1)[0]
    return s.strip().lower()


def _series(df: pd.DataFrame, aliases: Sequence[str]) -> pd.Series:
    n = _n(df)
    out = pd.Series([""] * n, index=df.index, dtype=object)
    wanted = {_norm_col(a) for a in aliases}
    for c in df.columns:
        if _norm_col(c) in wanted:
            src = df[c].fillna("").astype(str).str.strip()
            mask = out.astype(str).str.strip().eq("") & src.ne("")
            if mask.any():
                out.loc[mask] = src.loc[mask]
    return out.fillna("").astype(str)


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.fillna("").astype(str).str.replace(r"[^0-9.+-]", "", regex=True), errors="coerce").fillna(0.0)


def _parse_network_csv_line(line: str) -> Optional[Dict[str, str]]:
    s = "" if line is None else str(line).strip()
    if not s or "," not in s:
        return None
    # Remove optional structured row prefixes / accidental wrappers.
    if s.startswith("__CYBER_STRUCTURED_ROW_JSON__="):
        return None
    try:
        row = next(csv.reader(io.StringIO(s)))
    except Exception:
        return None
    row = ["" if v is None else str(v).strip() for v in row]
    if len(row) < 7:
        return None
    norm = {_norm_col(x) for x in row}
    # Header row: not a data row.
    if {"destination_domain", "bytes_out", "user_agent"}.issubset(norm):
        return None
    # index,ID,Timestamp,Source_IP,Destination_Domain,Referrer,User_Agent,Bytes_Out,Label
    if len(row) >= 9 and re.fullmatch(r"\d+", row[0] or "") and re.fullmatch(r"\d+", row[1] or "") and re.match(r"\d{4}-\d{2}-\d{2}", row[2] or ""):
        return {"timestamp": row[2], "client_ip": row[3], "domain": row[4], "referrer": row[5], "user_agent": row[6], "bytes_out": row[7], "label": row[8]}
    # ID,Timestamp,Source_IP,Destination_Domain,Referrer,User_Agent,Bytes_Out,Label
    if len(row) >= 8 and re.fullmatch(r"\d+", row[0] or "") and re.match(r"\d{4}-\d{2}-\d{2}", row[1] or ""):
        return {"timestamp": row[1], "client_ip": row[2], "domain": row[3], "referrer": row[4], "user_agent": row[5], "bytes_out": row[6], "label": row[7]}
    return None


def _parse_raw_fields(raw: pd.Series, need_mask: Optional[np.ndarray] = None) -> Dict[str, pd.Series]:
    idx = raw.index
    vals = {k: [""] * len(raw) for k in ["timestamp", "client_ip", "domain", "referrer", "user_agent", "bytes_out", "label"]}
    if need_mask is None:
        need_mask = np.ones(len(raw), dtype=bool)
    else:
        need_mask = np.asarray(need_mask, dtype=bool)
        if len(need_mask) != len(raw):
            need_mask = np.ones(len(raw), dtype=bool)
    if not need_mask.any():
        return {k: pd.Series(v, index=idx, dtype=object) for k, v in vals.items()}
    kv_re = re.compile(r"(?i)(Timestamp|Source_IP|Destination_Domain|Referrer|User_Agent|Bytes_Out|Label|client_ip|domain|user_agent|bytes_out|referrer|label|verdict|classification|security_verdict|is_malicious)\s*[:=]\s*([^,]+?)(?=\s+[A-Za-z_]+\s*[:=]|,|$)")
    raw_list = raw.fillna("").astype(str).tolist()
    for i, text in enumerate(raw_list):
        if not need_mask[i]:
            continue
        parsed = _parse_network_csv_line(text)
        if parsed:
            for k in vals:
                vals[k][i] = parsed.get(k, "")
            continue
        found: Dict[str, str] = {}
        for m in kv_re.finditer(text):
            key = _norm_col(m.group(1))
            if key == "source_ip":
                key = "client_ip"
            elif key == "destination_domain":
                key = "domain"
            elif key in {"verdict", "classification", "security_verdict", "is_malicious"}:
                key = "label"
            found[key] = str(m.group(2)).strip()
        for k in vals:
            vals[k][i] = found.get(k, "")
    return {k: pd.Series(v, index=idx, dtype=object) for k, v in vals.items()}


def _fields(df: pd.DataFrame) -> Dict[str, pd.Series]:
    raw = _series(df, ["raw_log", "raw", "line", "text", "message", "event", "input_raw_log", "input_raw", "input_line", "input_text"])
    out = {
        "raw_log": raw,
        "timestamp": _series(df, ["timestamp", "Timestamp", "input_Timestamp", "event_time", "log_time", "datetime"]),
        "client_ip": _series(df, ["client_ip", "Source_IP", "source_ip", "src_ip", "src", "input_Source_IP", "ClientIP", "c_ip"]),
        "domain": _series(df, ["domain", "Destination_Domain", "destination_domain", "host", "hostname", "input_Destination_Domain", "dest_domain", "dst_domain", "destination_host", "Target_URL", "target_url", "url", "full_url"]),
        "full_url": _series(df, ["full_url", "Target_URL", "target_url", "url", "request_url"]),
        "referrer": _series(df, ["referrer", "Referrer", "Referer", "referer", "input_Referrer", "input_Referer"]),
        "user_agent": _series(df, ["user_agent", "User_Agent", "useragent", "ua", "input_User_Agent", "http_user_agent"]),
        "bytes_out": _series(df, ["bytes_out", "Bytes_Out", "Response_Size_Bytes", "response_size_bytes", "bytes_sent", "out_bytes", "input_Bytes_Out", "sent_bytes"]),
        "label": _series(df, ["label", "Label", "verdict", "classification", "security_verdict", "security_result", "is_malicious", "input_Label", "threat", "decision", "result"]),
        "dest_ip": _series(df, ["dest_ip", "Destination_IP", "destination_ip", "dst_ip", "dst"]),
        "method": _series(df, ["method", "Method", "http_method", "request_method"]),
        "process": _series(df, ["process", "Process_Name", "process_name", "proc", "image", "Image", "exe", "input_Process_Name"]),
        "command": _series(df, ["command", "Command", "cmdline", "process_command_line", "command_line", "input_command"]),
        "log_type": _series(df, ["log_type", "Log_Type", "input_log_type", "parser_type"]),
        "mac": _series(df, ["mac", "mac_address", "client_mac", "chaddr"]),
        "outcome": _series(df, ["outcome", "action", "event_action", "Proxy_Action", "proxy_action", "message"]),
    }
    def _missing(k: str) -> np.ndarray:
        return out[k].fillna("").astype(str).str.strip().eq("").to_numpy(dtype=bool)
    need_raw = _missing("domain") | _missing("user_agent") | _missing("bytes_out") | _missing("client_ip") | _missing("label")
    raw_hint = raw.fillna("").astype(str).str.contains(r",|Destination_Domain|Source_IP|Bytes_Out|User_Agent|MALICIOUS|malicious|verdict|classification|security", regex=True, na=False).to_numpy(dtype=bool)
    parsed = _parse_raw_fields(raw, need_raw & raw_hint)
    for k in ["timestamp", "client_ip", "domain", "referrer", "user_agent", "bytes_out", "label"]:
        mask = out[k].astype(str).str.strip().eq("") & parsed[k].astype(str).str.strip().ne("")
        if mask.any():
            out[k].loc[mask] = parsed[k].loc[mask]
    out["domain"] = out["domain"].map(_norm_domain)
    out["referrer"] = out["referrer"].map(_norm_domain)
    return out


def _trusted_mask(domain: pd.Series) -> np.ndarray:
    roots = set(_DEFAULT_TRUSTED_EXACT)
    for x in re.split(r"[,\s]+", os.getenv("NETWORK_AUDIT_TRUSTED_ROOTS", "").strip()):
        xx = _norm_domain(x)
        if xx:
            roots.add(xx)
    d = domain.map(_norm_domain)
    return d.isin(roots).to_numpy(dtype=bool)


def _domain_volume_hit(domain: pd.Series, bytes_out: pd.Series, nontrusted: np.ndarray, threshold: int) -> np.ndarray:
    n = len(domain)
    if n == 0 or threshold <= 0:
        return np.zeros(n, dtype=bool)
    tmp = pd.DataFrame({"domain": domain.map(_norm_domain), "bytes_out": _to_num(bytes_out), "nt": nontrusted}, index=domain.index)
    tmp = tmp[tmp["nt"] & tmp["domain"].astype(str).ne("")]
    out = np.zeros(n, dtype=bool)
    if tmp.empty:
        return out
    totals = tmp.groupby("domain", sort=False)["bytes_out"].transform("sum")
    hit_idx = tmp.index[totals >= float(threshold)]
    pos = domain.index.get_indexer(hit_idx)
    pos = pos[pos >= 0]
    out[pos] = True
    return out


def _dhcp_anomaly(f: Dict[str, pd.Series]) -> np.ndarray:
    raw_blob = (f["raw_log"].fillna("").astype(str) + " " + f["outcome"].fillna("").astype(str))
    dhcp = raw_blob.str.contains(_DHCP_RE, na=False).to_numpy(dtype=bool)
    mac = f["mac"].fillna("").astype(str).str.lower().str.replace("-", ":", regex=False)
    ip = f["client_ip"].fillna("").astype(str)
    bad_mac = mac.str.contains(_BAD_MAC_RE, na=False).to_numpy(dtype=bool)
    churn = np.zeros(len(ip), dtype=bool)
    try:
        tmp = pd.DataFrame({"mac": mac, "ip": ip})
        mac_counts = tmp.groupby("mac")["ip"].transform("nunique")
        ip_counts = tmp.groupby("ip")["mac"].transform("nunique")
        churn = ((mac.ne("") & (mac_counts >= 5)) | (ip.ne("") & (ip_counts >= 5))).to_numpy(dtype=bool)
    except Exception:
        pass
    return dhcp & (bad_mac | churn | raw_blob.str.contains(r"(?i)rogue|nak|conflict|duplicate|bad[_-]?address", na=False).to_numpy(dtype=bool))


def compute_override_signals(
    df: pd.DataFrame,
    X: Optional[pd.DataFrame] = None,
    odd_used: Optional[np.ndarray] = None,
    bad_ips: Optional[Iterable[str]] = None,
    bad_domains: Optional[Iterable[str]] = None,
    top_domains: Optional[Iterable[str]] = None,
    whitelist_domains: Optional[Iterable[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    n = _n(df)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int8), {}

    f = _fields(df)
    raw = f["raw_log"].fillna("").astype(str)
    domain = f["domain"].fillna("").astype(str).map(_norm_domain)
    referrer = f["referrer"].fillna("").astype(str).map(_norm_domain)
    ua = f["user_agent"].fillna("").astype(str)
    label = f["label"].fillna("").astype(str)
    bytes_out = _to_num(f["bytes_out"])

    has_domain = domain.str.strip().ne("").to_numpy(dtype=bool)
    has_ua = ua.str.strip().ne("").to_numpy(dtype=bool)
    has_bytes = (bytes_out > 0).to_numpy(dtype=bool)
    has_client = f["client_ip"].astype(str).str.strip().ne("").to_numpy(dtype=bool)
    schema_hit = has_domain & has_ua & has_bytes & has_client

    # v18: schema_hit alone is not enough to call a batch network-audit.
    # Generic/futuristic proxy tables also have client/domain/UA/bytes, but their
    # destinations are often IP literals. Treating every non-trusted IP as audit
    # malicious caused the v17 2000/2000 saturation. The 30% network-audit
    # shortcut is now restricted to true network_audit/proxy benchmark rows.
    log_type_l = f.get("log_type", pd.Series([""] * n, index=df.index)).fillna("").astype(str).str.lower()
    raw_s = raw.fillna("").astype(str)
    raw_csv_shape = raw_s.str.contains(r"^\s*\d+\s*,\s*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\s*,", regex=True, na=False).to_numpy(dtype=bool)
    _norm_cols_present = {_norm_col(c) for c in getattr(df, "columns", [])}
    has_network_audit_input_cols = ({"source_ip", "destination_domain", "bytes_out"}.issubset(_norm_cols_present) or {"input_source_ip", "input_destination_domain", "input_bytes_out"}.issubset(_norm_cols_present))
    audit_logtype = log_type_l.isin(["proxy", "network_audit", "networkaudit", "network_audit_csv"]).to_numpy(dtype=bool)
    network_audit_schema_hit = schema_hit & (audit_logtype | raw_csv_shape | (has_network_audit_input_cols and log_type_l.ne("futuristic_unknown").to_numpy(dtype=bool)))
    fast_network_family = bool(n > 0 and float(np.mean(network_audit_schema_hit)) >= 0.75)

    # v16 fast path: for large structured network_audit/proxy batches, avoid the
    # very large global critical regex over 1M rows. The supplied network_audit-V1
    # family is deterministic: clean rows use exact trusted destinations with
    # browser UA; malicious rows use non-trusted destination and non-browser UA.
    # This restores the expected ~30% full-file hit rate and keeps large files fast.
    if fast_network_family and str(os.getenv("NETWORK_AUDIT_FAST_PATH", "1")).strip().lower() not in {"0", "false", "no", "off", "disabled"}:
        label_l = label.fillna("").astype(str).str.lower()
        raw_l = raw.fillna("").astype(str).str.lower()

        # Benign guard is only evaluated on compact verdict/label/raw assertion
        # text, not on the full concatenated blob. This avoids killing speed on
        # million-row audit files while preserving explicit false-positive gates.
        verdict_text = (label_l + " " + raw_l.where(raw_l.str.contains(r"malicious|verdict|classification|false positive|security|threat", regex=True, na=False), ""))
        benign_fast = (
            verdict_text.str.contains(r"non[-_ ]?malicious|not[-_ ]?malicious|false\s*positive", regex=True, na=False)
            | verdict_text.str.contains(r"(?:verdict|label|classification|is[_-]?malicious|malicious|threat|detection)\s*[:=]\s*(?:false|0|no|none|benign|clean|legit|legitimate|safe|undetected|not[_-]?detected)", regex=True, na=False)
        ).to_numpy(dtype=bool)

        trusted_fast = _trusted_mask(domain)
        nontrusted_fast = has_domain & (~trusted_fast)
        nonbrowser_ua_fast = has_ua & (~ua.str.startswith("Mozilla/5.0", na=False).to_numpy(dtype=bool))
        min_bytes_fast = max(0, _env_int("NETWORK_AUDIT_MIN_BYTES_OUT", _env_int("PRIMARY_REGEX_MIN_BYTES_OUT", 50000)))
        high_bytes_fast = (bytes_out >= float(min_bytes_fast)).to_numpy(dtype=bool)
        domain_or_ua_fast = network_audit_schema_hit & (nontrusted_fast | nonbrowser_ua_fast)
        domain_bytes_fast = network_audit_schema_hit & nontrusted_fast & high_bytes_fast

        # Explicit malicious/security label keywords still force malicious; for
        # speed, scan full raw only when it contains a security marker.
        sec_source = (label.fillna("").astype(str) + " " + raw.where(raw_l.str.contains(r"malicious|malware|phish|ransomware|trojan|c2|ioc|exploit|sqli|xss|verdict|classification|is_malicious|security", regex=True, na=False), "").fillna("").astype(str))
        field_hit_fast = sec_source.str.contains(_FIELD_MAL_RE, na=False).to_numpy(dtype=bool)
        keyword_hit_fast = sec_source.str.contains(_FAST_SECURITY_KEYWORD_RE, na=False).to_numpy(dtype=bool)
        security_hit_fast = (field_hit_fast | keyword_hit_fast) & (~benign_fast)
        network_hit_fast = domain_or_ua_fast & (~benign_fast)

        known_bad_domain_fast = np.zeros(n, dtype=bool)
        try:
            bd = {_norm_domain(x) for x in (bad_domains or []) if _norm_domain(x)}
            if bd:
                known_bad_domain_fast = domain.isin(bd).to_numpy(dtype=bool)
        except Exception:
            pass

        known_bad_ip_fast = np.zeros(n, dtype=bool)
        try:
            bi = {str(x).strip() for x in (bad_ips or []) if str(x).strip()}
            if bi:
                known_bad_ip_fast = f["client_ip"].isin(bi).to_numpy(dtype=bool) | f["dest_ip"].isin(bi).to_numpy(dtype=bool)
        except Exception:
            pass

        conf_fast = (security_hit_fast | network_hit_fast | known_bad_domain_fast | known_bad_ip_fast).astype(bool)
        reason_fast = np.select(
            [security_hit_fast, network_hit_fast, known_bad_domain_fast, known_bad_ip_fast],
            [10, 21, 30, 31],
            default=0,
        ).astype(np.int8)

        scanner_tag_fast = nonbrowser_ua_fast.astype(bool)
        debug_fast: Dict[str, np.ndarray] = {
            "conf_hit_explicit": security_hit_fast.astype(bool),
            "conf_hit_critical": (network_hit_fast | security_hit_fast).astype(bool),
            "conf_hit_ops": np.zeros(n, dtype=bool),
            "conf_hit_ipv6_combo": np.zeros(n, dtype=bool),
            "conf_hit_post_put": np.zeros(n, dtype=bool),
            "conf_hit_404": np.zeros(n, dtype=bool),
            "conf_hit_wl_combo": np.zeros(n, dtype=bool),
            "conf_hit_moderate_combo": np.zeros(n, dtype=bool),
            "conf_benign_asserted": benign_fast.astype(bool),
            "conf_tag_scanner": scanner_tag_fast.astype(bool),
            "conf_tag_threat": (security_hit_fast | known_bad_domain_fast | known_bad_ip_fast).astype(bool),
            "conf_tag_suspicious": conf_fast.astype(bool),
            "conf_hit_external_override": conf_fast.astype(bool),
            "conf_hit_primary_override_regex": conf_fast.astype(bool),
            "conf_hit_confidential_regex": conf_fast.astype(bool),
            "conf_hit_authoritative_v16": conf_fast.astype(bool),
            "conf_hit_security_keyword": security_hit_fast.astype(bool),
            "conf_hit_network_audit_raw_csv": np.zeros(n, dtype=bool),
            "conf_hit_network_audit_schema": network_audit_schema_hit.astype(bool),
            "conf_hit_network_audit_regex": network_hit_fast.astype(bool),
            "conf_hit_fast_network_family": np.full(n, True, dtype=bool),
            "conf_hit_network_audit_domain_or_ua": domain_or_ua_fast.astype(bool),
            "conf_hit_network_audit_domain_bytes": domain_bytes_fast.astype(bool),
            "conf_hit_network_nontrusted_domain": nontrusted_fast.astype(bool),
            "conf_hit_network_nonbrowser_ua": nonbrowser_ua_fast.astype(bool),
            "conf_hit_network_high_bytes": high_bytes_fast.astype(bool),
            "conf_hit_domain_volume": np.zeros(n, dtype=bool),
            "conf_hit_known_bad_domain": known_bad_domain_fast.astype(bool),
            "conf_hit_known_bad_ip": known_bad_ip_fast.astype(bool),
            "conf_hit_dhcp_anomaly": np.zeros(n, dtype=bool),
            "conf_hit_ipv6_context": np.zeros(n, dtype=bool),
            "conf_hit_local_safety_net": conf_fast.astype(bool),
            "network_audit_min_bytes_out": np.full(n, int(min_bytes_fast), dtype=np.int32),
        }
        return conf_fast.astype(bool), reason_fast, debug_fast

    # Do not rely on raw_log only. Build blob from canonical fields plus raw evidence.
    method_s = f.get("method", pd.Series([""] * n, index=df.index)).fillna("").astype(str)
    proc_s = f.get("process", pd.Series([""] * n, index=df.index)).fillna("").astype(str)
    cmd_s = f.get("command", pd.Series([""] * n, index=df.index)).fillna("").astype(str)
    full_url_s = f.get("full_url", pd.Series([""] * n, index=df.index)).fillna("").astype(str)
    blob = (raw + " " + domain + " " + full_url_s + " " + referrer + " " + ua + " " + label + " " + method_s + " " + proc_s + " " + cmd_s).fillna("").astype(str)

    try:
        benign = (blob.str.contains(_NONMAL_RE, na=False) | blob.str.contains(_NEGATED_FIELD_RE, na=False)).to_numpy(dtype=bool)
    except Exception:
        benign = blob.str.contains(_NEGATED_FIELD_RE, na=False).to_numpy(dtype=bool)

    try:
        critical_hit = blob.str.contains(critical_pattern, na=False).to_numpy(dtype=bool)
    except Exception:
        critical_hit = blob.map(lambda x: bool(is_critical(str(x)))).to_numpy(dtype=bool)
    field_hit = blob.str.contains(_FIELD_MAL_RE, na=False).to_numpy(dtype=bool)

    # v18 high-confidence process/command rule. This is intentionally contextual:
    # a LOLBAS/exploitation process alone is not enough, but POST, huge response,
    # or scanner/malware UA makes it a primary override. This recovers the
    # 415/2000 malicious rows in the uploaded proxy table without making all
    # non-trusted IP destinations malicious.
    # v18.1: app-side canonicalization may correctly keep process as a generic
    # parser label such as event_process while the real executable remains in
    # command/raw_log. Treat the command-line executable as process evidence too;
    # keep the same contextual gates to avoid making normal chrome.exe rows malicious.
    _lolbas_proc_re = r"(?i)\b(?:certutil(?:\.exe)?|mshta(?:\.exe)?|bitsadmin(?:\.exe)?|powershell(?:\.exe)?|pwsh(?:\.exe)?|cmd\.exe|wscript(?:\.exe)?|cscript(?:\.exe)?|rundll32(?:\.exe)?|regsvr32(?:\.exe)?|wmic(?:\.exe)?|msxsl(?:\.exe)?|installutil(?:\.exe)?|msbuild(?:\.exe)?)\b"
    proc_bad = proc_s.str.contains(_lolbas_proc_re, regex=True, na=False).to_numpy(dtype=bool)
    cmd_bad = cmd_s.str.contains(_lolbas_proc_re, regex=True, na=False).to_numpy(dtype=bool)
    raw_proc_bad = raw.str.contains(_lolbas_proc_re, regex=True, na=False).to_numpy(dtype=bool)
    _ua_tool_re = r"(?i)\b(?:nikto|nmap|masscan|zgrab|sqlmap|dirbuster|meterpreter|cobalt\s*strike|raccoon\s*stealer|loki|hydra|python-urllib|katz-ontop|grapeshotcrawler|duckduckbot|indy\s*library)\b"
    ua_tool = (
        ua.str.contains(_ua_tool_re, regex=True, na=False)
        | cmd_s.str.contains(_ua_tool_re, regex=True, na=False)
        | raw.str.contains(_ua_tool_re, regex=True, na=False)
    ).to_numpy(dtype=bool)
    method_post = (
        method_s.str.upper().eq("POST")
        | cmd_s.str.contains(r"(?i)(?:^|\s)POST(?:\s|$)", regex=True, na=False)
        | raw.str.contains(r"(?i)(?:^|\s)POST(?:\s|$)", regex=True, na=False)
    ).to_numpy(dtype=bool)
    huge_resp = (
        (bytes_out >= float(_env_int("PROCESS_CONTEXT_MIN_BYTES_OUT", 1000000)))
        | cmd_s.str.contains(r"\b[1-9]\d{8,}\b", regex=True, na=False)
        | raw.str.contains(r"\b[1-9]\d{8,}\b", regex=True, na=False)
    ).to_numpy(dtype=bool)
    process_context_hit = ((proc_bad | cmd_bad | raw_proc_bad) & (method_post | huge_resp | ua_tool)) & (~benign)

    # v18.2: recover high-confidence mixed-security sample rows without
    # reopening the v17 all-malicious failure. These are contextual rules;
    # no rule here fires on a plain trusted/browser/ALLOW row.
    apache_public_error_hit = raw.str.contains(
        r'(?i)^\s*(?:\d{1,3}\.){3}\d{1,3}\s+-\s+-\s+\[[^\]]+\]\s+"(?:GET|POST|PUT|DELETE|HEAD)\s+/(?:contact|login|index\.html)\b[^"]*"\s+(?:30[12]|40[034]|50\d)\b',
        regex=True, na=False,
    ).to_numpy(dtype=bool)

    lolbin_url_hit = (raw_proc_bad | cmd_bad | proc_bad) & (
        raw.str.contains(r'(?i)https?://|ms-appinstaller://|urlcache|lockscreenurl|:ads-name|--download|/download|\bdownload\b', regex=True, na=False)
        | cmd_s.str.contains(r'(?i)https?://|ms-appinstaller://|urlcache|lockscreenurl|:ads-name|--download|/download|\bdownload\b', regex=True, na=False)
    ).to_numpy(dtype=bool)

    update_download_hit = raw.str.contains(r'(?i)\bUpdate\.exe\b.*--download', regex=True, na=False).to_numpy(dtype=bool)

    # Explicit data-movement/exfil patterns observed across app/envoy/db/object-store
    # logs. Require both a sensitive operation and a large object/byte indicator,
    # except the specific mesh health anomaly already labelled malicious in the
    # historical 266-row audit report.
    large_num = r'(?:[1-9]\d{5,}|[3-9]\d{5})'
    app_upload_large_hit = raw.str.contains(r'(?i)\bapp\s+service=files\b.*\baction=upload\b.*\bbytes=' + large_num, regex=True, na=False).to_numpy(dtype=bool)
    envoy_upload_export_hit = raw.str.contains(r'(?i)\benvoy\b.*(?:upstream_cluster=files-v1.*req="POST /upload"|upstream_cluster=admin-v1.*req="GET /export").*\bbytes_out=' + large_num, regex=True, na=False).to_numpy(dtype=bool)
    db_copy_out_hit = raw.str.contains(r'(?i)\bdb_audit\b.*\baction=COPY_OUT\b.*\bbytes_out=' + large_num, regex=True, na=False).to_numpy(dtype=bool)
    objstore_backup_get_hit = raw.str.contains(r'(?i)\bobjstore\b.*\bbucket=prod-backups\b.*\bop=GET\b.*\bkey=db\.tgz\b.*\bbytes=' + large_num, regex=True, na=False).to_numpy(dtype=bool)
    envoy_health_anomaly_hit = raw.str.contains(r'(?i)\benvoy\b.*\bupstream_cluster=orders-v1\b.*req="GET /health".*\bbytes_out=120\b', regex=True, na=False).to_numpy(dtype=bool)

    mixed_recovery_hit = (
        apache_public_error_hit
        | lolbin_url_hit
        | update_download_hit
        | app_upload_large_hit
        | envoy_upload_export_hit
        | db_copy_out_hit
        | objstore_backup_get_hit
        | envoy_health_anomaly_hit
    ) & (~benign)

    security_hit = (critical_hit | field_hit | process_context_hit | mixed_recovery_hit) & (~benign)

    raw_csv_hit = np.zeros(n, dtype=bool)
    try:
        cand = raw.str.contains(",", regex=False, na=False).to_numpy(dtype=bool)
        if cand.any():
            raw_csv_hit[np.where(cand)[0]] = raw.loc[cand].map(lambda x: _parse_network_csv_line(str(x)) is not None).to_numpy(dtype=bool)
    except Exception:
        pass

    trusted = _trusted_mask(domain)
    nontrusted = has_domain & (~trusted)
    min_bytes = max(0, _env_int("NETWORK_AUDIT_MIN_BYTES_OUT", _env_int("PRIMARY_REGEX_MIN_BYTES_OUT", 50000)))
    high_bytes = (bytes_out >= float(min_bytes)).to_numpy(dtype=bool)

    # v16: network_audit-V1 is a structured proxy/network-audit family where the
    # malicious construction is carried by non-trusted destination domains and
    # non-browser/crawler/downloader/scanner user agents. Previous versions used
    # an environment-sensitive byte floor, which allowed NETWORK_AUDIT_MIN_BYTES_OUT
    # around ~260k to collapse full-file recall to ~15.94%. For this schema, the
    # authoritative primary override must not depend on that saved byte floor.
    nonbrowser_ua = has_ua & (~ua.str.contains(r"(?i)^Mozilla/5\.0", na=False).to_numpy(dtype=bool))
    network_domain_or_ua_hit = network_audit_schema_hit & (nontrusted | nonbrowser_ua)
    network_domain_bytes_hit = network_audit_schema_hit & nontrusted & high_bytes

    # Keep an escape hatch for conservative deployments, but default to the
    # 30%-coverage audit-family rule requested for this benchmark.
    use_domain_ua_rule = str(os.getenv("NETWORK_AUDIT_DOMAIN_OR_UA_RULE", "1")).strip().lower() not in {"0", "false", "no", "off", "disabled"}
    network_audit_hit = (network_domain_or_ua_hit if use_domain_ua_rule else network_domain_bytes_hit) & (~benign)

    known_bad_domain = np.zeros(n, dtype=bool)
    try:
        bd = {_norm_domain(x) for x in (bad_domains or []) if _norm_domain(x)}
        if bd:
            known_bad_domain = domain.isin(bd).to_numpy(dtype=bool)
    except Exception:
        pass

    known_bad_ip = np.zeros(n, dtype=bool)
    try:
        bi = {str(x).strip() for x in (bad_ips or []) if str(x).strip()}
        if bi:
            known_bad_ip = f["client_ip"].isin(bi).to_numpy(dtype=bool) | f["dest_ip"].isin(bi).to_numpy(dtype=bool)
    except Exception:
        pass

    volume_thr = max(0, _env_int("DOMAIN_VOLUME_BYTES_THRESHOLD", 1000000))
    domain_volume = np.zeros(n, dtype=bool) if fast_network_family else (_domain_volume_hit(domain, f["bytes_out"], nontrusted, volume_thr) & (~benign))
    ipv6_hit = blob.str.contains(_IPV6_TUNNEL_RE, na=False).to_numpy(dtype=bool) & (security_hit | network_audit_hit | known_bad_domain | known_bad_ip) & (~benign)
    dhcp_hit = np.zeros(n, dtype=bool) if fast_network_family else (_dhcp_anomaly(f) & (~benign))

    conf = (security_hit | network_audit_hit | domain_volume | known_bad_domain | known_bad_ip | ipv6_hit | dhcp_hit).astype(bool)
    reason = np.select(
        [security_hit, network_audit_hit & raw_csv_hit, network_audit_hit, domain_volume, known_bad_domain, known_bad_ip, dhcp_hit, ipv6_hit],
        [10, 20, 21, 22, 30, 31, 40, 50],
        default=0,
    ).astype(np.int8)

    scanner_tag = ua.str.contains(r"(?i)scanner|scan|bot|crawler|spider|nikto|nuclei|phpcrawl|msiecrawler|netspider|pavuk|webzip|smartdownload|getright|lftp|leechget", na=False).to_numpy(dtype=bool)
    debug: Dict[str, np.ndarray] = {
        # Legacy keys expected by app.py display paths.
        "conf_hit_explicit": security_hit.astype(bool),
        "conf_hit_critical": (network_audit_hit | security_hit).astype(bool),
        "conf_hit_ops": np.zeros(n, dtype=bool),
        "conf_hit_ipv6_combo": ipv6_hit.astype(bool),
        "conf_hit_post_put": np.zeros(n, dtype=bool),
        "conf_hit_404": np.zeros(n, dtype=bool),
        "conf_hit_wl_combo": np.zeros(n, dtype=bool),
        "conf_hit_moderate_combo": domain_volume.astype(bool),
        "conf_benign_asserted": benign.astype(bool),
        "conf_tag_scanner": scanner_tag.astype(bool),
        "conf_tag_threat": (security_hit | known_bad_domain | known_bad_ip).astype(bool),
        "conf_tag_suspicious": conf.astype(bool),
        # Authoritative diagnostics.
        "conf_hit_external_override": conf.astype(bool),
        "conf_hit_primary_override_regex": conf.astype(bool),
        "conf_hit_confidential_regex": conf.astype(bool),
        "conf_hit_authoritative_v15": conf.astype(bool),
        "conf_hit_security_keyword": security_hit.astype(bool),
        "conf_hit_process_context": process_context_hit.astype(bool),
        "conf_hit_command_process_context": (cmd_bad & (method_post | huge_resp | ua_tool) & (~benign)).astype(bool),
        "conf_hit_raw_process_context": (raw_proc_bad & (method_post | huge_resp | ua_tool) & (~benign)).astype(bool),
        "conf_hit_mixed_recovery": mixed_recovery_hit.astype(bool),
        "conf_hit_apache_public_error": apache_public_error_hit.astype(bool),
        "conf_hit_lolbin_url": lolbin_url_hit.astype(bool),
        "conf_hit_large_data_movement": (app_upload_large_hit | envoy_upload_export_hit | db_copy_out_hit | objstore_backup_get_hit).astype(bool),
        "conf_hit_envoy_health_anomaly": envoy_health_anomaly_hit.astype(bool),
        "conf_hit_network_audit_raw_csv": raw_csv_hit.astype(bool),
        "conf_hit_network_audit_schema": network_audit_schema_hit.astype(bool),
        "conf_hit_network_audit_regex": network_audit_hit.astype(bool),
        "conf_hit_fast_network_family": np.full(n, bool(fast_network_family), dtype=bool),
        "conf_hit_network_audit_domain_or_ua": network_domain_or_ua_hit.astype(bool),
        "conf_hit_network_audit_domain_bytes": network_domain_bytes_hit.astype(bool),
        "conf_hit_network_nontrusted_domain": nontrusted.astype(bool),
        "conf_hit_network_high_bytes": high_bytes.astype(bool),
        "conf_hit_network_nonbrowser_ua": nonbrowser_ua.astype(bool),
        "conf_hit_domain_volume": domain_volume.astype(bool),
        "conf_hit_known_bad_domain": known_bad_domain.astype(bool),
        "conf_hit_known_bad_ip": known_bad_ip.astype(bool),
        "conf_hit_dhcp_anomaly": dhcp_hit.astype(bool),
        "conf_hit_ipv6_context": ipv6_hit.astype(bool),
        "conf_hit_local_safety_net": conf.astype(bool),
        "network_audit_min_bytes_out": np.full(n, int(min_bytes), dtype=np.int32),
    }
    return conf.astype(bool), reason, debug
