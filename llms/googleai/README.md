This directory contains langchaingo provider for Google's models.

* In the main `googleai` directory: provider for Google AI
  (https://ai.google.dev/)
* In the `vertex` directory: provider for GCP Vertex AI
  (https://cloud.google.com/vertex-ai/)
* In the `palm` directory: provider for the legacy PaLM models.

Both the `googleai` and `vertex` providers give access to Gemini-family
multi-modal LLMs, and both now run on one SDK, `google.golang.org/genai`, which
reaches either backend from the same client.

The `vertex` package is therefore a thin wrapper: it fixes the backend to Vertex AI, takes the cloud project from the options or `GOOGLE_CLOUD_PROJECT` and refuses to start without one, and takes the location from the options, `GOOGLE_CLOUD_LOCATION`, `GOOGLE_CLOUD_REGION` or `CLOUD_ML_REGION`, else `us-central1`. Every capability — generation, streaming, tools, thinking, structured output, embeddings — comes from the `googleai` door, so the two cannot drift apart. The package used to carry its own copy of that adapter on the deprecated `cloud.google.com/go/vertexai/genai` SDK, along with a code generator; both are gone.

----

Testing:

The test code between `googleai` and `vertex` is also shared, and lives in
the `shared_test` directory. The same tests are run for both providers.
