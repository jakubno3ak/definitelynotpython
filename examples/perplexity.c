#include "ops.h"
#include "ops_kernels.h"
#include "tokenizer.h"
#include "transformer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *read_text(const char *path, int max_bytes) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    perror(path);
    exit(1);
  }
  char *text = malloc(max_bytes + 1);
  int n = fread(text, 1, max_bytes, f);
  fclose(f);
  text[n] = '\0';
  return text;
}

// -log p that the model gives to `target` as the next token
static double neg_log_prob(Matrix logits, int target) {
  int n = mat_size(logits);
  float *p = malloc(n * sizeof(float));
  memcpy(p, logits.data, n * sizeof(float));
  kernel_softmax_row(p, n);
  double nll = -log(p[target]);
  free(p);
  return nll;
}

// Usage: perplexity [naive|omp|blas] [text file]   Env: MODEL, BYTES (8192), WINDOW (seq_len - 1)
int main(int argc, char **argv) {
  if (argc > 1 && strcmp(argv[1], "omp") == 0)
    ops_set_backend(BACKEND_OMP);
  if (argc > 1 && strcmp(argv[1], "blas") == 0)
    ops_set_backend(BACKEND_BLAS);
  const char *path = argc > 2 ? argv[2] : "data/TinyStories-valid.txt";
  const char *model = getenv("MODEL") ? getenv("MODEL") : "models/stories15M.bin";
  int max_bytes = getenv("BYTES") ? atoi(getenv("BYTES")) : 8192;

  Transformer t;
  load_transformer(&t, model);
  Tokenizer tok;
  tokenizer_load(&tok, "models/tokenizer.bin", t.config.vocab_size);
  RunState state = run_state_create(t.config);

  char *text = read_text(path, max_bytes);
  int *tokens = malloc((strlen(text) + 1) * sizeof(int));
  int n = tokenizer_encode(&tok, text, tokens);

  // The KV cache holds seq_len positions: score the text in windows of up to seq_len - 1
  // tokens, each window starts fresh after BOS. WINDOW shortens it to compare models fairly.
  int window = getenv("WINDOW") ? atoi(getenv("WINDOW")) : t.config.seq_len - 1;
  if (window > t.config.seq_len - 1)
    window = t.config.seq_len - 1;
  double nll = 0.0;
  int scored = 0;
  for (int start = 0; start < n; start += window) {
    int bos = 1;
    forward(&t, &state, &bos, 1, 0); // logits now predict tokens[start]
    int end = start + window < n ? start + window : n;
    for (int i = start; i < end; i++) {
      nll += neg_log_prob(state.logits, tokens[i]);
      scored++;
      forward(&t, &state, &tokens[i], 1, i - start + 1); // predict tokens[i + 1]
    }
  }

  printf("%s: %d tokens in %d windows, mean -log p %.4f, perplexity %.2f\n",
         strrchr(model, '/') + 1, scored, (n + window - 1) / window, nll / scored,
         exp(nll / scored));

  free(tokens);
  free(text);
  run_state_free(&state);
  tokenizer_free(&tok);
  free_transformer(&t);
  return 0;
}
