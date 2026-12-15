# Source and third-party notices

- Fleetor core was copied from an existing working tree, including uncommitted
  work. The source HEAD and original per-file hashes are in PROVENANCE.json.
  The source working tree had no project-level license at preparation. The destination
  Harness2RL repository already includes an Apache-2.0 LICENSE, which is preserved.
- Branch behavior/prompts contain retained ARES-compatible implementation and
  attribution; naming compatibility does not establish independent authorship.
  Ownership and redistribution scope require project-owner review before publication.
- Slime integration originated in a Slime working tree. The compatibility baseline
  is recorded in examples/rl_frameworks/slime/SLIME_COMMIT. Slime's Apache-2.0 license text is
  reproduced in third_party/slime/LICENSE; original attribution is retained in the
  reference source rather than copying the entire training framework here.
- The release does not bundle Slime, Megatron, SGLang, tokenizer/model weights,
  benchmark data, or internal sandbox SDKs. Obtain those under their own terms.
- The synthetic lookup fixture and release integration tests/documentation were
  prepared for this release copy. Existing third-party attribution remains in place;
  the repository license does not replace separately supplied dependencies' terms.

- SWE retention includes R2E-Gym-derived schemas, prompts, tool scripts (including
  StrReplaceEditor) and log parsing from the original Fleetor tree. Source comments
  and attribution are retained. Editor history configurability and an alias were
  added in the release copy. Per-file input hashes are in PROVENANCE.json. These
  files need the same third-party provenance/license review before publication;
  this preparation does not assert a new license for them. SWE-bench and the
  Docker client are optional external packages, not vendored implementations.
