# 2.09 — How does pulse width change laser heating in a TEM?

[Challenge description and dataset](../2.09_README.md)

## Submitted projects

The original repositories, videos, and write-ups may include later changes.

| Project | Team | Original repository | Presentation | Write-up |
| :--- | :--- | :--- | :--- | :--- |
| [**Physics-based temperature model for pulsed laser heating in TEM**](./Pulsed_Laser_Temperature/)<br>📁 [`Pulsed_Laser_Temperature`](./Pulsed_Laser_Temperature/) | Sakibul Islam Sazzad | [GitHub](https://github.com/SakibulIslamSazzad/mic3-laser-heating-tem/tree/f8283b72f40abbcfe540f6137bc24dad253f1a76) | [Video](https://drive.google.com/file/d/1O2uU3SCO_Qhf6hDk-kRSwKMmbWQFRZsl/view) | [Document](https://docs.google.com/document/d/10-9aq51LzxejRMfZv0WsS7gez1AdL5-JIXE9hV55pjw/edit) |
| [**ThermoPulse: designing laser pulse width for heating in a TEM**](./ThermoPulse/)<br>📁 [`ThermoPulse`](./ThermoPulse/) | Alif Jawad | [GitHub](https://github.com/Alif1831/thermopulse/tree/e3b7cfd56af164e22f6d7f3b605de76f6e14d2cb) | [Video](https://drive.google.com/file/d/1jDb-tqhzsC-zJJ7dkOl9tGTANW6F4hRi/view?usp=sharing) | [Document](https://drive.google.com/file/d/1A2P4VQ8WbTtiODynyTdzX53Sh5GemC2b/view?usp=sharing) |
| [**How does pulse width change laser heating in a TEM?**](./Pulse_Width_Bolluk/)<br>📁 [`Pulse_Width_Bolluk`](./Pulse_Width_Bolluk/) | Meltem Bolluk, Serzat Safaltin, Mason Freund, Mehedi Hassan Dipu | [GitHub](https://github.com/meltembolluk-oss/tem-pulse-width-heating) | [Video](https://youtu.be/upr_v9bzhWM) | [Document](https://drive.google.com/file/d/1jv5bUJ3uCLYzvrbpqVhJtzaAJetY7jni/view?usp=sharing) |
| [**Short Pulse, Hot Film: how pulse width changes laser heating in a transmission electron microscope**](./Short_Pulse_Hot_Film/)<br>📁 [`Short_Pulse_Hot_Film`](./Short_Pulse_Hot_Film/) | Eduard A. Duta Costache, John Tember, Anders Källberg | [GitHub](https://github.com/TEAM-ONE-AI/mic3-waviks-2.9) | [Video](https://youtu.be/oVc4079w_z0) | [Document](https://github.com/TEAM-ONE-AI/mic3-waviks-2.9/blob/main/docs/Waviks_Laser_Heating_Report.pdf) |
| [**PulseMap – Pulse Duration and Transient Heating of WSeₓ on Suspended Graphene and MoSe₂**](./PulseMap/)<br>📁 [`PulseMap`](./PulseMap/) | Adarsh Varikkassery Jagadheesh Chandran, Laia Villalobos Ramos | [GitHub](https://github.com/laiavira695/PulseMap) | [Video](https://youtu.be/zGHzDPg8AIU) | [Document](https://docs.google.com/document/d/1px1BEukFfQCas2CvewqHxdzqePTz_Lnp/edit#heading=h.ogy4hjquwyhq) |
| [**How does pulse width change laser heating in a TEM? (Ben Wolf, Waviks, Inc.)**](./Pulse_Width_Miller/)<br>📁 [`Pulse_Width_Miller`](./Pulse_Width_Miller/) | Garrett Miller, Tommy Wong | [GitHub](https://github.com/tommycwong/MicroscopyHackathon2026-2.9In-situTEM-laser-TeamTIBML) | [Video](https://www.youtube.com/watch?v=JfWOW6euguc) | [Document](https://docs.google.com/document/d/1VrG22tSgPsOGaj222cu7VoNDZpqv19je/edit?usp=sharing&ouid=109519414593958026393&rtpof=true&sd=true) |
| [**Is a shorter laser pulse worth testing on MoSe2?**](./Shorter_Pulses_MoSe2/)<br>📁 [`Shorter_Pulses_MoSe2`](./Shorter_Pulses_MoSe2/) | Kevin Sutherland, Joshua R. Evans, Teodoro Lima | [GitHub](https://github.com/teolima99/UCMerced-Team-microscopy-hackathon-3/tree/main/challenges/c2_09_laser_heating) | [Video](https://drive.google.com/file/d/1MhYXba1-1mK0AtuaE57m3V4d_RrksiBO/view) | [Document](https://github.com/teolima99/UCMerced-Team-microscopy-hackathon-3/blob/main/challenges/c2_09_laser_heating/writeup/writeup.pdf) |
| [**Laser Pulse Duration and Thin Film Heating**](./Thin_Film_Heating/)<br>📁 [`Thin_Film_Heating`](./Thin_Film_Heating/) | Frane Andrić, Fabijan Pitlović, Lovro Blagić | [GitHub](https://github.com/pitfa19/mic-hackathon-3/tree/90cb294c857f33314dc136cde728b26b919ce823/tasks/2.9/reproduction) | [Video](https://drive.google.com/file/d/1K5FZO6QLJWyXAuzGQuGm_81sAUw3_cL_/view) | [Document](https://drive.google.com/file/d/1lNK3FWXcTCoaGJwJxWvOmb2dUaC_ooxC/view) |

<details>
<summary>Source commits and timestamps</summary>

| Project folder | Commit | Date and time (EST) |
| :--- | :--- | ---: |
| [`Pulsed_Laser_Temperature`](./Pulsed_Laser_Temperature/) | [`3978b52`](https://github.com/sakibulislamsazzad/mic3-laser-heating-tem/commit/3978b529085a12cc7c0b4c81b38c3e8f01248241) | 2026-12-16 07:06:53 |
| [`ThermoPulse`](./ThermoPulse/) | [`e3b7cfd`](https://github.com/alif1831/thermopulse/commit/e3b7cfd56af164e22f6d7f3b605de76f6e14d2cb) | 2026-12-15 22:23:31 |
| [`Pulse_Width_Bolluk`](./Pulse_Width_Bolluk/) | [`a9fe296`](https://github.com/meltembolluk-oss/tem-pulse-width-heating/commit/a9fe29654112ceae424cc1c124e2243a5bc5e4e3) | 2026-12-17 17:08:36 |
| [`Short_Pulse_Hot_Film`](./Short_Pulse_Hot_Film/) | [`0d7f908`](https://github.com/team-one-ai/mic3-waviks-2.9/commit/0d7f9086de0155715771725cae898c333bfb1727) | 2026-12-17 14:39:32 |
| [`PulseMap`](./PulseMap/) | [`ad8304a`](https://github.com/laiavira695/pulsemap/commit/ad8304a5700b92bee9abae038dfa8037be105c8e) | 2026-12-17 17:52:37 |
| [`Pulse_Width_Miller`](./Pulse_Width_Miller/) | [`bc33cc3`](https://github.com/tommycwong/microscopyhackathon2026-2.9in-situtem-laser-teamtibml/commit/bc33cc3ca4bf98b94b3cfa2319fb954bec6d1519) | 2026-12-17 21:26:12 |
| [`Shorter_Pulses_MoSe2`](./Shorter_Pulses_MoSe2/) | [`6505b86`](https://github.com/teolima99/ucmerced-team-microscopy-hackathon-3/commit/6505b86d8202db194300ca4e74fd13cd8b874851) | 2026-12-17 23:26:02 |
| [`Thin_Film_Heating`](./Thin_Film_Heating/) | [`b0a3f99`](https://github.com/pitfa19/mic-hackathon-3/commit/b0a3f995b576a373c136e5145ffc255071352433) | 2026-12-17 23:58:48 |

</details>
