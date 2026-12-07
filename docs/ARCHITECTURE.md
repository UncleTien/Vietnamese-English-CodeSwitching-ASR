# Architecture (Mermaid source; renders on GitHub)
```mermaid
sequenceDiagram
  participant A as Audio
  participant E as Encoder
  participant T as RNN-T search
  participant C as CTC head
  participant S as Spotter
  participant Q as Acceptance (original / P5 / P1)
  participant F as Fusion
  A->>E: features
  E->>T: encoder states
  E->>C: CTC log-probabilities
  T-->>F: baseline words
  C->>S: frame posteriors
  S->>Q: candidates + diagnostics
  Q-->>F: accepted hits (never more than the original)
  F-->>A: output text
```
