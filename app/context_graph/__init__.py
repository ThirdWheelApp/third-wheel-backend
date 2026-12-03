"""
Context graph: what Thirdwheel knows about each person, and about each couple.

- schema.py    kinds, visibilities, and the extraction contract (prompt + JSON schema)
- store.py     loading a graph for a given audience, and every deletion path
- extract.py   turning part of a conversation into graph changes (LLM + checks in code)
- retrieve.py  choosing what to show the guide this turn (BM25 + personalized
               PageRank + salience) and rendering it
- service.py   when extraction runs (during long sessions and at the end)

Privacy is enforced in code at load time: a joint session can only ever load
the couple's shared facts and the share labels of items a partner asked to
raise; a person's private facts are only ever loaded for that person.
"""
