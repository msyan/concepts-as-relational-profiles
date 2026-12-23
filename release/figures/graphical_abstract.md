# Graphical abstract source

_Editable text source for the locally rendered graphical abstract in `graphical_abstract.png` and `graphical_abstract.pdf`._

---

```mermaid
flowchart LR
    accTitle: Relational Profile Study Overview
    accDescr: A concept and its finite probe relations pass through split-A centering and a shared ridge readout to held-out directional reconstruction. The study yields a centering lesson, an exploratory developmental trajectory, and explicit evidential limits.

    concept["Concept representation<br/>and finite probe relations"] --> center["Split-A centering<br/>and cosine profiles"]
    center --> readout["Shared ridge readout<br/>fit on A only"]
    readout --> held_out["Held-out split B<br/>directional cosine"]

    held_out --> control["Control lesson<br/>Uncentered shuffle: 0.975<br/>Centered shuffle: 0.035"]
    held_out --> dynamics["Developmental hypothesis<br/>Peak, valley, partial rebound<br/>Three scales; one run each"]
    held_out --> limits["Evidential boundary<br/>Direction, not magnitude or mechanism<br/>Independent replication needed"]

    classDef process fill:#EAF2F8,stroke:#0072B2,color:#17202A
    classDef finding fill:#E8F6F3,stroke:#009E73,color:#17202A
    classDef caution fill:#FDF2E9,stroke:#D55E00,color:#17202A
    class concept,center,readout,held_out process
    class control,dynamics finding
    class limits caution
```
