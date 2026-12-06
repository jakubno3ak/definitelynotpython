// Command-line options shared by the example programs (getopt). Include first: getopt is POSIX.
#ifndef ARGS_H
#define ARGS_H
#define _POSIX_C_SOURCE 200809L

#include "ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  const char *model;
  const char *positional; // prompt or text file, the first non-option argument
  float temperature;      // -t  0 = argmax
  int sample_k;           // -k  top-k sampling, 0 = off
  float top_p;            // -p  top-p sampling, 0 = off
  int seed;               // -s
  int show_top;           // -K  print the K most likely next tokens
  const char *att_dump;   // -a  attention dump file
  int runs;               // -r  llm_bench
  int decode;             // -n  llm_bench decode tokens
  int bytes;              // -B  perplexity text bytes
  int window;             // -w  perplexity window, 0 = seq_len - 1
} Args;

// opts: the option letters this program accepts besides -b, -m and -h (every option takes a value)
static Args parse_args(int argc, char **argv, const char *opts, const char *usage) {
  Args a = {.model = "models/stories15M.bin",
            .seed = 42,
            .runs = 5,
            .decode = 128,
            .bytes = 8192};
  char spec[64] = "hb:m:";
  for (const char *o = opts; *o; o++) {
    size_t n = strlen(spec);
    spec[n] = *o;
    spec[n + 1] = ':';
    spec[n + 2] = '\0';
  }
  int c;
  while ((c = getopt(argc, argv, spec)) != -1) {
    switch (c) {
    case 'b':
      if (strcmp(optarg, "naive") == 0)
        ops_set_backend(BACKEND_NAIVE);
      else if (strcmp(optarg, "omp") == 0)
        ops_set_backend(BACKEND_OMP);
      else if (strcmp(optarg, "blas") == 0)
        ops_set_backend(BACKEND_BLAS);
      else {
        fprintf(stderr, "Unknown backend %s (naive|omp|blas)\n", optarg);
        exit(1);
      }
      break;
    case 'm':
      a.model = optarg;
      break;
    case 't':
      a.temperature = atof(optarg);
      break;
    case 'k':
      a.sample_k = atoi(optarg);
      break;
    case 'p':
      a.top_p = atof(optarg);
      break;
    case 's':
      a.seed = atoi(optarg);
      break;
    case 'K':
      a.show_top = atoi(optarg);
      break;
    case 'a':
      a.att_dump = optarg;
      break;
    case 'r':
      a.runs = atoi(optarg);
      break;
    case 'n':
      a.decode = atoi(optarg);
      break;
    case 'B':
      a.bytes = atoi(optarg);
      break;
    case 'w':
      a.window = atoi(optarg);
      break;
    default: // -h or an unknown option
      fprintf(stderr, "Usage: %s %s\n", argv[0], usage);
      exit(c == 'h' ? 0 : 1);
    }
  }
  if (optind < argc)
    a.positional = argv[optind];
  return a;
}

#endif
