import hashlib
import re
from urllib.parse import urlparse

import pandas as pd

KB_FILE = "license_kb_v2.csv"
CLEAN_FILE = "kb_clean.csv"
HASH_FILE = "kb_clean.sha256"

# यहाँ अपने असली official domains डालें। खाली list = URL check बंद।
ALLOWED_HOSTS = ["punjab.gov.pk", "dlims.punjab.gov.pk"]

COLS = ["id", "title", "text", "source_url", "last_updated", "language"]


def host_allowed(url):
    if not ALLOWED_HOSTS:
        return True
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS)


def strip_html(text):
    text = re.sub(r"(?is)<script.*?>.*?</script>", "", text)
    return re.sub(r"<[^>]*>", "", text).strip()


def load_kb(path):
    df = pd.read_csv(path)
    for col in COLS:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()
    for col in ["title", "text"]:
        df[col] = df[col].apply(strip_html)
    return df


def main():
    df = load_kb(KB_FILE)
    total = len(df)

    df = df.drop_duplicates(subset=["id"])
    df = df[(df["title"] != "") & (df["text"] != "")]

    bad = df[~df["source_url"].apply(host_allowed)]
    if len(bad):
        print(f"WARNING: {len(bad)} rows dropped (URL allowed list mein nahi):")
        print(bad[["id", "source_url"]].to_string(index=False))
    df = df[df["source_url"].apply(host_allowed)]

    if df.empty:
        raise SystemExit("Koi valid record nahi bacha. ALLOWED_HOSTS check karein.")

    df.to_csv(CLEAN_FILE, index=False, encoding="utf-8")

    with open(CLEAN_FILE, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(HASH_FILE, "w") as f:
        f.write(digest)

    print(f"{total} rows padhe, {len(df)} rows '{CLEAN_FILE}' mein save hue.")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()