# GitHub release plan

1. Replace machine-specific configuration with independent chat, embedding, wake-word, VAD, transcription, and synthesis settings. Keep managed llama.cpp and add an offline demo for reviewers.
2. Share the conversation pipeline between the terminal and voice transports. Complete memory recall and make microphone and playback resources explicit.
3. Isolate vectors by embedding model, retain access to legacy indexes, and batch document writes in a single SQLite transaction. Measure ingestion before and after batching to evaluate whether native application code is warranted.
4. Keep runtime data and model weights out of release artifacts. Document supported configurations and verify the wheel, offline pipeline, provider contracts, and deployment workflow in GitHub Actions.
