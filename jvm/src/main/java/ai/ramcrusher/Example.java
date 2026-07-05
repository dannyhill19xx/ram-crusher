package ai.ramcrusher;

import java.nio.file.Files;
import java.nio.file.Path;

/**
 * The vision in a few lines: annotate a store, point it at a model, ingest a
 * corpus far larger than RAM, and query it — the never-swap tiering + query-aware
 * selection all happen in the native core beneath this API.
 */
@ContextStore(model = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf", k = 8)
public final class Example {
    public static void main(String[] args) throws Exception {
        try (RamCrusher rc = new RamCrusher(
                "models/qwen2.5-0.5b-instruct-q4_k_m.gguf", /*budget auto*/ 0, /*k*/ 8)) {
            rc.ingest(Files.readString(Path.of("corpus.txt")));   // corpus may be >> RAM
            System.out.println(rc.answer("What is the access code for Project Meridian?"));
        }
    }
}
