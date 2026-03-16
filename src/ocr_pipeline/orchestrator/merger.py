"""Merge region OCR results in spatial reading order."""


def merge_regions(regions: list[dict]) -> list[dict]:
    return sorted(regions, key=lambda r: (
        r.get("page_num", 0),
        r.get("bbox", [0, 0, 0, 0])[1],  # top y1
        r.get("bbox", [0, 0, 0, 0])[0],  # left x1
    ))


def merge_and_group(regions: list[dict]) -> list[dict]:
    """Merge regions and group by page. Returns [{page_num, regions: [...]}]."""
    sorted_regions = merge_regions(regions)
    pages = {}
    for r in sorted_regions:
        pn = r.get("page_num", 0)
        if pn not in pages:
            pages[pn] = []
        pages[pn].append(r)
    return [{"page_num": pn, "regions": regs} for pn, regs in sorted(pages.items())]
