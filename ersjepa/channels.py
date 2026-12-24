"""通道归类：BIDS 类型或通道名 → 信号类型（configs/signals.yaml 里的键）；单位换算。"""
import re

BIDS_TYPE = {
    "EEG": "eeg", "EOG": "eog", "VEOG": "eog", "HEOG": "eog", "ECG": "ecg", "EKG": "ecg", "EMG": "semg",
    "SEEG": "ieeg", "ECOG": "ieeg", "DBS": "ieeg", "IEEG": "ieeg",
    "GSR": "eda", "EDA": "eda", "SCR": "eda", "RESP": "resp", "PPG": "ppg", "EGG": "egg_gastric",
}
MNE_TYPE = {"eeg": "eeg", "eog": "eog", "ecg": "ecg", "emg": "semg", "seeg": "ieeg", "ecog": "ieeg", "dbs": "ieeg",
            "mag": "meg_mag", "grad": "meg_grad", "gsr": "eda", "resp": "resp"}

_ELEC = re.compile(r"^(fpz|fp\d|afz|af\d|fz|f\d{1,2}|fcz|fc\d|ftz|ft\d{1,2}|cz|c\d|t\d{1,2}|cpz|cp\d|tpz|tp\d{1,2}|pz|p\d{1,2}|poz|po\d|oz|o\d|iz|i\d|nz)$")
_REF = re.compile(r"^(m1|m2|a1|a2|m1m2|a1a2|ref|le|avg|ar|cs2|tp9|tp10)$")
_LEAD = re.compile(r"^(ecg[\s_:-]*)?(i|ii|iii|avr|avl|avf|v[1-9]r?|ml(i|ii|iii)|mcl\d?|d1|d2|d3)$", re.I)       # 心电标准导联
_RULES = [
    ("skip", re.compile(r"sp\s?o2|sa\s?o2|osat|pulse|^hr$|heart ?rate|temp|position|posizione|^pos$|snor|mic|event|marker|status|trigger|^stat$|light|cap(no)?|etco2|co2|vns|annotation|dc\d|bpm|beat|^tag$|^mk$|battery|acc|gyr|mag[xyz]?$")),
    ("eog", re.compile(r"eog|\b(loc|roc|e1|e2|reye|leye|r\.?eye|l\.?eye)\b|eye")),
    ("ecg", re.compile(r"\b(ecg|ekg)|ecg|ekg")),
    ("semg", re.compile(r"emg|chin|\b(lat|rat|leg|tib|dx1|sx1)|submental|masseter")),
    ("ppg", re.compile(r"pleth|ppg|\bbvp\b")),
    ("abp", re.compile(r"\b(abp|art|ibp)\b|arterial")),
    ("eda", re.compile(r"\b(eda|gsr|scr|scl)\b|skin ?cond")),
    ("resp", re.compile(r"resp|flow|flusso|nasal|therm|term|chest|thor|tora|abd|addome|effort|belt|cannula")),
]


def tokens(name):
    s = re.sub(r"^(eeg|poly|seeg)[\s:_]+", "", name.strip().lower())
    return [t for t in re.split(r"[\s\-/:_]+", s.replace(".", "")) if t]


def is_scalp_name(name):
    """10-20 / 10-10 电极名（可带参考，如 C3-M2、EEG Fpz-Cz、Fc5.）。"""
    t = tokens(name)
    return bool(t) and any(_ELEC.match(x) for x in t) and all(_ELEC.match(x) or _REF.match(x) or x in ("eeg",) for x in t)


def from_name(name):
    """按名字猜信号类型；认不出返回 None（不处理，但原始文件都在）。"""
    n = name.strip().lower()
    if not n or n in ("-", "."):
        return None
    if _LEAD.match(n):
        return "ecg"
    if is_scalp_name(name):
        return "eeg"
    for prof, rx in _RULES:
        if rx.search(n):
            return None if prof == "skip" else prof
    return "eeg" if n.startswith("eeg") else None


_STRONG = [("eog", re.compile(r"(^|[^a-z])(l|r|left|right|avg|h|v|bi|uni)*[\s_\-]*[hv]?eo(g|gh|gv)?\b|(^|[^a-z])(heo|veo)[grlud]?\b|eog", re.I)),
           ("ecg", re.compile(r"(^|[^a-z])e[ck]g", re.I)), ("semg", re.compile(r"(^|[^a-z])emg|(^|[^a-z])chin\b", re.I))]


_MISC = _STRONG + [("ppg", re.compile(r"pleth|(^|[^a-z])ppg", re.I)), ("resp", re.compile(r"^resp", re.I))]


def correct(name, sig, bids_type=None):
    """类型表写的是 EEG，名字却明明白白是眼电、心电或肌电：以名字为准。类型写成 MISC / OTHER 的，名字足够明确时也认。"""
    if sig is None and (bids_type or "").strip().upper() in ("MISC", "OTHER"):
        return next((k for k, rx in _MISC if rx.search(name)), None)
    if sig != "eeg":
        return sig
    if re.match(r"(status|trig|trigger|sti\s?\d*|marker|event|annotation|bdf ann)", name.strip(), re.I):
        return None
    return next((k for k, rx in _STRONG if rx.search(name)), sig)


def norm(name):
    """比对通道名用：去掉 POL / EEG 之类的前缀、-Ref 后缀、空格和大小写差异。"""
    s = re.sub(r"^(pol|eeg|seeg|ecog|ieeg|emg|meg)[\s_:]+", "", name.strip().lower())
    return re.sub(r"([-_ ]?(ref|le|avg))$|[\s.]", "", s)


_CONTACT = re.compile(r"^[a-z]{1,6}'?\d{1,3}$")


def is_contact(name):
    """颅内电极的触点名：单个（LA12、B'3）或双极（LA1-LA2）。直流口、心电、呼吸等名字不算。"""
    n = norm(name)
    p = n.split("-")
    return len(p) <= 2 and all(_CONTACT.match(x) for x in p) and not _LEAD.match(n) and not any(rx.search(n) for _, rx in _RULES)


def from_bids(bids_type):
    return BIDS_TYPE.get((bids_type or "").strip().upper())


_VOLT = {"v": 1e6, "volt": 1e6, "volts": 1e6, "mv": 1e3, "uv": 1.0, "microv": 1.0, "microvolt": 1.0, "microvolts": 1.0, "nv": 1e-3}
_SIEMENS = {"s": 1e6, "ms": 1e3, "us": 1.0, "microsiemens": 1.0, "microsiemen": 1.0}
_TESLA = {"t": 1e15, "ft": 1.0, "pt": 1e3}
_TESLA_M = {"t/m": 1e13, "ft/cm": 1.0}


def unit_factor(unit, target):
    """原始单位 → 目标单位的系数。认不出单位时系数为 1，并把原始单位写进索引（缩放本身与单位无关）。"""
    u = (unit or "").strip().replace("µ", "u").replace("μ", "u").replace("\u00b5", "u").lower()
    table = {"uV": _VOLT, "uS": _SIEMENS, "fT": _TESLA, "fT/cm": _TESLA_M}.get(target)
    if table and u in table:
        return table[u], target
    return 1.0, (unit or "").strip() or "unknown"


_PLAUSIBLE = {"uV": (0.05, 2e4), "fT": (1.0, 1e6), "fT/cm": (0.1, 1e5), "uS": (1e-3, 1e2), "mmHg": (0.5, 300)}


def unit_ok(unit, spread):
    """波动幅度（四分位距）在该单位下是否合理。来源把单位写错时，绝对幅度不能当特征用；缩放后的波形不受影响。"""
    if unit not in _PLAUSIBLE:
        return False
    lo, hi = _PLAUSIBLE[unit]
    return bool(lo <= spread <= hi)
