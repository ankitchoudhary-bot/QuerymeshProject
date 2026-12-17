#!/usr/bin/env python
"""Rebuild the OpenSearch index from the PDFs already in data/pdfs.

Use this when the index was lost (e.g. Docker was reinstalled). It runs the
same steps as the Airflow DAG -- arXiv metadata -> Docling parse -> figure
enrichment -> chunk -> Jina embed -> bulk index -- but for every PDF on disk,
so no search query is needed. Indexing is upsert-by-chunk-id, so it is safe
to re-run.

Run on your PC (needs Docling, a Jina key, a running OpenSearch, and -- unless
--no-vision -- the Ollama vision model that ingestion used originally):

  docker compose up -d opensearch
  $env:OPENSEARCH_URL="http://localhost:9200"       # PowerShell; overrides .env
  $env:OPENSEARCH_USERNAME=""; $env:OPENSEARCH_PASSWORD=""
  python deploy/reindex_pdfs.py            # add --dry-run first to list the PDFs
"""
import argparse
import asyncio
from pathlib import Path


def discover_ids(pdf_dir: str) -> list[str]:
    """arXiv ids (with version) from <pdf_dir>/<id>.pdf file names."""
    return sorted(p.stem for p in Path(pdf_dir).glob("*.pdf"))


class _NoVision:
    """Stand-in for FigureEnricher when vision enrichment is skipped."""

    async def enrich(self, parsed):
        return parsed


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", default="data/pdfs")
    ap.add_argument("--index", default="querymesh-papers")
    ap.add_argument("--no-vision", action="store_true", help="skip Ollama figure descriptions")
    # same values IngestionPipeline hardcodes
    ap.add_argument("--vision-model", default="qwen3-vl:4b")
    ap.add_argument("--vision-url", default="http://172.28.240.1:11434")
    ap.add_argument("--cache-dir", default="data/parsed_cache",
                    help="Docling output is cached here so a failed run never re-parses (slow on CPU)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    ids = discover_ids(a.pdf_dir)
    print(f"{len(ids)} PDFs in {a.pdf_dir}: {', '.join(ids)}")
    if a.dry_run or not ids:
        return 0

    from querymesh.airflow.tasks import chunk_document, embed_and_index
    from querymesh.ingestion import ArxivClient, DoclingParser, IngestionPipeline, PdfDownloader
    from querymesh.ingestion.atom_parser import parse_feed
    from querymesh.ingestion.document_models import ParsedDocument
    from querymesh.ingestion.figure_enricher import FigureEnricher
    from querymesh.vision.ollama import OllamaVisionModel

    async with ArxivClient() as client:  # one request for all ids
        xml = await client._fetch_page({"id_list": ",".join(ids), "max_results": len(ids)})
    papers = parse_feed(xml)
    print(f"arXiv returned metadata for {len(papers)} of {len(ids)} papers")

    downloader = PdfDownloader(storage_dir=a.pdf_dir)
    pipeline = IngestionPipeline(downloader=downloader, parser=DoclingParser())
    pipeline.figure_enricher = (
        _NoVision() if a.no_vision
        else FigureEnricher(vision_model=OllamaVisionModel(model=a.vision_model, base_url=a.vision_url))
    )

    total, failed = 0, []
    try:
        for i, paper in enumerate(papers, 1):
            try:
                cache = Path(a.cache_dir) / f"{paper.arxiv_id}.json"
                if cache.exists():
                    parsed = ParsedDocument.model_validate_json(cache.read_text(encoding="utf-8"))
                    print(f"[{i}/{len(papers)}] {paper.arxiv_id}: using cached Docling parse")
                else:
                    pdf = downloader.path_for(paper.arxiv_id)
                    if not pdf.exists():
                        pdf = await downloader.download(paper.arxiv_id, paper.pdf_url)
                    parsed = pipeline.parser.parse(
                        pdf_path=pdf, arxiv_id=paper.arxiv_id, title=paper.title, abstract=paper.abstract)
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(parsed.model_dump_json(), encoding="utf-8")
                parsed = await pipeline.figure_enricher.enrich(parsed)   # fast; retried every run
                chunks = chunk_document(parsed.model_dump(mode="json"))
                blank = [c for c in chunks if not (c.get("text") or "").strip()]
                if blank:  # embedding APIs reject empty strings
                    kinds = sorted({c.get("chunk_type", "text") for c in blank})
                    print(f"    skipping {len(blank)} chunks with empty text (types: {kinds})")
                    chunks = [c for c in chunks if (c.get("text") or "").strip()]
                n = await embed_and_index(chunks, index_name=a.index)
                total += n
                print(f"[{i}/{len(papers)}] {paper.arxiv_id}: {n} chunks indexed")
            except Exception as exc:  # noqa: BLE001 - keep going, report at the end
                failed.append(paper.arxiv_id)
                print(f"[{i}/{len(papers)}] {paper.arxiv_id}: FAILED: {exc}")
    finally:
        await downloader.aclose()

    print(f"done: {total} chunks indexed, {len(failed)} failed {failed or ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
