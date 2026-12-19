# 2.11 — Single-Bond Kinetics from Particle Diffusion

[Challenge description and dataset](../2.11_README.md)

## Submitted projects

The original repositories, videos, and write-ups may include later changes.

| Project | Team | Original repository | Presentation | Write-up |
| :--- | :--- | :--- | :--- | :--- |
| [**Counting molecular handshakes with a camera**](./Molecular_Handshakes/)<br>📁 [`Molecular_Handshakes`](./Molecular_Handshakes/) | Charlotte Gerhaher, Eduar Mock, Stephanie Gstöttenmayr | [GitHub](https://github.com/EduardMock/MicroscopyHackathon-phage-kinetics/tree/main) | [Video](https://www.youtube.com/watch?v=1HLm-5DZsa0) | [Document](https://github.com/EduardMock/MicroscopyHackathon-phage-kinetics/blob/main/paper/summary_2.11.pdf) |
| [**Physics-based inference of multivalent phage–LPS binding kinetics from single-particle tracks**](./Multivalent_Phage_Kinetics/)<br>📁 [`Multivalent_Phage_Kinetics`](./Multivalent_Phage_Kinetics/) | Ziyu Dong, Kurt T. Schalper | [GitHub](https://github.com/zoeyyyy429/phage-lps-kinetics/tree/9f47e76a79bfe22611448bede4c6592ac7817c19) | [Video](https://youtu.be/wlHgotwCszw) | [Document](https://github.com/zoeyyyy429/phage-lps-kinetics/blob/main/writeup.pdf) |
| [**phage_tracking_kinetics**](./Phage_Tracking_Kinetics/)<br>📁 [`Phage_Tracking_Kinetics`](./Phage_Tracking_Kinetics/) | Eva Evdokimova | [GitHub](https://github.com/Eva-Evd/phage_tracking_kinetics_hackaton) | [Video](https://youtu.be/sqtJhxCEZdM) | [Document](https://github.com/Eva-Evd/phage_tracking_kinetics_hackaton/blob/main/method.pdf) |
| [**EXplicit O-antigen Diffusion Inference of Anchors**](./Explicit_O_Antigen_Diffusion/)<br>📁 [`Explicit_O_Antigen_Diffusion`](./Explicit_O_Antigen_Diffusion/) | Timur Demerci, Gregor Samonig | [GitHub](https://github.com/tdmerci/exodia) | [Video](https://www.youtube.com/watch?v=eeW2m9B1U8A) | [Document](https://github.com/tdmerci/exodia/blob/main/writeup/EXODIA_writeup.pdf) |
| [**How Many Bonds Hold a Phage? Inferring Binding Kinetics from Motion**](./How_Many_Bonds/)<br>📁 [`How_Many_Bonds`](./How_Many_Bonds/) | Nishanta Baral, Brenda Alvarez | [GitHub](https://github.com/NishantaBaral/phage-tracking-kinetics) | [Video](https://www.youtube.com/watch?v=js1jyvU43Xk) | [Document](https://github.com/NishantaBaral/phage-tracking-kinetics/blob/main/reports/summary.pdf) |
| [**Counting phage–LPS bonds from motion alone: a physical hidden Markov model of single-bond kinetics**](./Phage_LPS_Bonds/)<br>📁 [`Phage_LPS_Bonds`](./Phage_LPS_Bonds/) | Willy Willcov Kevin Menacho Nacho, Cecilia Jhoana Vergara Zeballos, Pablo Jesus Pardo Alcocer, Jhonatan Alvarado Mamani, Jhosselin Sthaicy Bustamante Escobar, Willy Samuel Paz Colque | [GitHub](https://github.com/willymenacho/Single_bond_kinetics.git) | [Video](https://drive.google.com/drive/folders/1ksTdHaw47fU7HQRM8sbpJgZaC86oYxsI?usp=sharing) | [Document](https://docs.google.com/document/d/1OQxuhmIeSA9NMdNyZSwvk5mQghqJ3DCgTAElj5BvHTY/edit?usp=sharing) |
| [**Single-bond kinetics: audit of pooled scores**](./Pooled_Scores_Audit/)<br>📁 [`Pooled_Scores_Audit`](./Pooled_Scores_Audit/) | Fabijan Pitlović, Lovro Blagić, Frane Andrić | [GitHub](https://github.com/pitfa19/mic-hackathon-3/tree/main/tasks/2.11) | [Video](https://drive.google.com/file/d/1a6jK4Px7GM-isF58PLXtH2jjNxpyU7M7/view) | [Document](https://drive.google.com/file/d/1BAc_GEovVpI_CTZH0Oq0EzF7YDDa53in/view) |

<details>
<summary>Source commits and timestamps</summary>

| Project folder | Commit | Date and time (EST) |
| :--- | :--- | ---: |
| [`Molecular_Handshakes`](./Molecular_Handshakes/) | [`ff212fa`](https://github.com/eduardmock/microscopyhackathon-phage-kinetics/commit/ff212fa3d90a4006af0e34de415647d19abf4f56) | 2026-12-17 11:31:08 |
| [`Multivalent_Phage_Kinetics`](./Multivalent_Phage_Kinetics/) | [`9f47e76`](https://github.com/zoeyyyy429/phage-lps-kinetics/commit/9f47e76a79bfe22611448bede4c6592ac7817c19) | 2026-12-17 11:20:33 |
| [`Phage_Tracking_Kinetics`](./Phage_Tracking_Kinetics/) | [`1413914`](https://github.com/eva-evd/phage_tracking_kinetics_hackaton/commit/141391492539e6b0308b28593c45aee07abdd08b) | 2026-12-17 15:01:56 |
| [`Explicit_O_Antigen_Diffusion`](./Explicit_O_Antigen_Diffusion/) | [`f478d37`](https://github.com/tdmerci/exodia/commit/f478d3741271fb92dc7b6f5ea30d4110ecfc9f55) | 2026-12-17 18:00:44 |
| [`How_Many_Bonds`](./How_Many_Bonds/) | [`3183d69`](https://github.com/nishantabaral/phage-tracking-kinetics/commit/3183d6931493cd964c6a7fb9374d0e796b2ad3ae) | 2026-12-17 15:37:12 |
| [`Phage_LPS_Bonds`](./Phage_LPS_Bonds/) | [`06faea3`](https://github.com/willymenacho/single_bond_kinetics/commit/06faea3b9713b7045b82e10820de86d94af6de89) | 2026-12-17 22:26:00 |
| [`Pooled_Scores_Audit`](./Pooled_Scores_Audit/) | [`b0a3f99`](https://github.com/pitfa19/mic-hackathon-3/commit/b0a3f995b576a373c136e5145ffc255071352433) | 2026-12-17 23:58:48 |

</details>
