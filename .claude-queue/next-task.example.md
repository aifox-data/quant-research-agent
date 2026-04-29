# Example queued task

Implement the SEC EDGAR ingestion module per docs/ARCHITECTURE.md
roadmap item #1.

Requirements:
- Follow the code style of src/quant_agent/ingestion/arxiv_loader.py
- Add tests in tests/test_sec_edgar.py
- Document caveats (rate limits, ticker→CIK resolution) in code comments
- Stop after roughly 90 minutes of work even if not complete

Write a summary to .claude-queue/last-summary.md when done.
