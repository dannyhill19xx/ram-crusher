package ai.ramcrusher;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * Mark a class as a RAM Crusher context store. The framework binds it to the
 * native core under a never-swap RAM budget, so the application can query a
 * corpus far larger than physical memory without managing tiers itself.
 *
 * <pre>{@code
 *   @ContextStore(model = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf", k = 8)
 *   class KnowledgeBase { }
 * }</pre>
 */
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.TYPE)
public @interface ContextStore {
    /** GGUF path or native model id for the [3a] compute core. */
    String model() default "";

    /** RAM budget in bytes for the never-swap guard ([1]); 0 = auto (a fraction of free RAM). */
    long budgetBytes() default 0;

    /** Retrieval fan-out (top-k chunks/pages) for [3b]/[2]. */
    int k() default 8;
}
