# LLM Brand Visibility

**Live app:** https://llm-brand-visibility.streamlit.app/

Checks how often AI assistants recommend a brand, compared with its competitors, when a shopper asks a question that names no brand.

## What it does

1. Writes 10 non-branded buyer queries. Any query that names a tracked brand is thrown away and replaced.
2. Puts each query to one or more AI assistants: Gemini, Groq, Perplexity, Claude or OpenAI.
3. Counts which brands are named and in what order. Failed queries are left out of the scores.
4. Shows who beats you, and how the assistants differ.
5. Drafts up to 5 fixes, and flags any count in a fix that does not match the run.
6. **A person approves, edits or rejects each fix and signs off.** The client report can be downloaded only after that.

## Run it

```
pip install -r requirements.txt
streamlit run brand_visibility_dashboard.py
```

Bring your own API key. The app does not save keys or results. Use **Save run** to keep a record.

## Test it

```
pip install pytest
python -m pytest tests
```

## Files

| File | What it holds |
|---|---|
| `brand_visibility_dashboard.py` | The screens |
| `visibility_core.py` | AI providers, counting, fix checks, client report |
| `tests/test_core.py` | Tests that need no API key |

## Known limits

- Mentions are found by matching text, not meaning. For a brand named after a common word, use **More options**.
- Gemini runs have no live web search.
- AI answers change from run to run. One run is a snapshot.
