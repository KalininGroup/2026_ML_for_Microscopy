<!-- Original text from the Miro board "Microscopy Hackathon 3" (https://miro.com/app/board/uXjVH5mMH78=/), retrieved 2026-12-16. Links are given as <URL>. -->

3.13. AI Skill Factory for Autonomous Microscopy (Christoph Koch, Manish Kumar and Meng Zhao, Humboldt University of Berlin)

Challenge:
Develop an AI framework that discovers, generates and validates reusable experimental skills by experimenting on digital twins, and generalises them to new conditions and, potentially, other microscopes.
An LLM agent develops LLM-free skills: plain Python functions that later run on the twin without any LLM, tested under unseen seeded conditions. Skills (fixed names): tem_autofocus (TEM/STEM), eucentric_height, center_c2_aperture, find_particles (by size or aspect ratio), raster_count (raster, stitch, count).

Input:
TEM twin with AutoScript and free lens control (skills.prepare(task, seed)): default Au specimen with random misalignments, or any other specimen (may take longer to compute). The SEM twin is available too; the scored tasks are on the TEM
The factory may use the twin's ground truth while it learns; the skills may not

Expected output:
A folder of skill files with no LLM calls inside
The factory (prompts, agent loop) that produced them

Score:
Fraction of passed checks per skill over seeded conditions, mean over skills; missing skills score 0. Test: python -m mlm3.skills skills_folder

GitHub: MLM3_Challenges/skill_factory <https://github.com/christophys/MLM3_Challenges/tree/main/skill_factory>

Contacts: Christoph Koch (christoph.koch@hu-berlin.de), Meng Zhao (Meng.Zhao@physik.hu-berlin.de), Manish Kumar (manish.kumar.1@hu-berlin.de)
