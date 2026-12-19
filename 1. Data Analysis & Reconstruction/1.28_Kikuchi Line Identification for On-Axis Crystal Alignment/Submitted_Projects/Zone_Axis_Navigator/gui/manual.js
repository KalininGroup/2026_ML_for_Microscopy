// User manual. One source for the Manual tab and for the assistant's answers.
// Each section: id, t (title), s (one-paragraph summary the assistant can quote), k (extra search words), h (HTML body).
// BENCH: browser engine on the 36 held-out abTEM test patterns (kikuchi_abtem_test.npz), [true distance from [110] in deg, error in deg, match score].
const BENCH=[[0.40,0.007,.81],[0.81,0.019,.81],[1.18,0.022,.83],[1.20,0.024,.83],[1.22,0.027,.82],[1.58,0.022,.82],[1.63,0.035,.81],[2.04,0.044,.79],[2.37,0.048,.78],[2.45,0.045,.78],[2.47,0.046,.77],[2.87,0.042,.75],[3.05,0.047,.77],[3.21,0.057,.77],[3.28,0.047,.77],[3.60,0.063,.79],[3.67,0.054,.77],[3.69,0.064,.78],[3.96,0.058,.78],[4.11,0.072,.74],[4.14,0.059,.77],[4.29,0.074,.75],[4.52,0.069,.79],[4.74,0.077,.75],[4.86,0.077,.75],[4.91,0.078,.76],[4.93,0.077,.74],[5.29,0.080,.77],[5.35,0.077,.77],[5.77,0.075,.74],[6.18,0.092,.73],[6.60,0.106,.76],[7.02,0.109,.71],[7.44,0.090,.73],[7.86,0.086,.77],[8.29,null,.28]];

const MANUAL=[
{id:'start',t:'Quick start',k:'begin first use how to steps getting started tutorial guide',
s:'Open one Kikuchi pattern, read whether it is alignable and the α and β tilt to the target zone axis in the result panel, apply it on the stage, record a new pattern, and repeat until the panel says Aligned (pole within 0.15° of the beam).',
h:`<ol class="steps">
<li><b>Open a pattern.</b> Drag a FluCam image onto the pattern view, or press <i>Open pattern</i>. Uncompressed TIFF, PNG and JPEG work. The file stays on your computer. To look around first, pick one of the seven measured examples under the view.</li>
<li><b>Read the result.</b> The panel says whether the pattern is <a href="#m-alignable">alignable</a>, names the nearest reachable zone axis, and gives the α and β tilt that brings it onto the beam, each with an uncertainty. Choose another zone axis in the menu below if you need one.</li>
<li><b>Apply it on the stage</b> and record a new pattern.</li>
<li><b>Repeat</b> until the panel says <i>Aligned</i>. The pole is then within 0.15° of the beam.</li></ol>
<p>On a new microscope, check the <a href="#m-settings">instrument settings</a> first. To learn the routine without a microscope, use the <a href="#m-practice">practice microscope</a>. The <a href="#m-orientation">Orientation</a> tab shows the crystal in 3D.</p>`},

{id:'screen',t:'The screen at a glance',k:'layout tabs interface panels where buttons overview theme night mode colour scheme switch',
s:'The tabs are Analyse (read one pattern), Orientation (the crystal in 3D and every zone axis within reach), Practice (a simulated microscope), Tilt series (many patterns and stage calibration) and Manual. The assistant sits beside them, the model switch (all zone axes or [110] only), Instrument settings and the light/dark theme switch are at the top right.',
h:`<dl class="defs">
<dt>Analyse</dt><dd>Open one pattern and get the tilt. The pattern view is on the left, the result in the middle.</dd>
<dt>Orientation</dt><dd>The crystal in 3D, its Euler angles, an inverse pole figure, a map of every zone axis the holder can reach, and the band list. See <a href="#m-orientation">The Orientation tab</a>.</dd>
<dt>Practice</dt><dd>A simulated microscope. Tilt the stage yourself, or let the assistant do it.</dd>
<dt>Tilt series</dt><dd>Analyse many patterns at once, compare them with the recorded stage tilts, and calibrate the α axis.</dd>
<dt>Manual</dt><dd>This text.</dd>
<dt>Assistant</dt><dd>Answers questions about the current pattern and this manual, and carries out commands such as <i>load the aligned example</i> or <i>move β by −0.5</i>. On a narrow screen it sits below the other panels.</dd>
<dt>Model</dt><dd><i>All zone axes</i> or <i>[110] only</i>. See <a href="#m-models">Two models</a>.</dd>
<dt>Instrument settings</dt><dd>Camera scale, beam disc size, camera rotation and the stage axes.</dd>
<dt>Theme switch</dt><dd>The sun and moon switch at the top right changes between the light and the dark theme. Until you use it, the page follows the setting of your computer; afterwards your choice is remembered in this browser. You can also tell the assistant <i>dark mode</i> or <i>light mode</i>.</dd></dl>`},

{id:'viewer',t:'Reading the pattern view',k:'cross cyan orange lines rings arrow cleaned raw image overlay picture fit region annulus poles red dots ticks other zone axes',
s:'The cyan cross marks the direct beam, the orange cross marks the [110] pole, coloured lines are the edges of the strongest Kikuchi bands, and the thin rings are 1° steps of tilt around the beam. Two dashed circles mark the ring of the pattern used for the fit.',
h:`<dl class="defs">
<dt>Cleaned image</dt><dd>The raw image on a log scale, with the smooth fall-off around the beam removed, the contrast evened out and the slow background filtered away. The bands then look equally strong at every distance from the beam. Switch <i>Cleaned</i> off to see the raw image.</dd>
<dt><span class="sw" style="background:#2fe0f2"></span>Cyan cross</dt><dd>The centre of the direct beam, from a circle fitted to the edge of the bright disc.</dd>
<dt><span class="sw" style="background:#ff4f00"></span>Orange cross</dt><dd>The pole of the target zone axis ([110] in the [110] model), where its bands meet. When the pole lies outside the view, an orange arrow at the edge points towards it. The small circle around the cross shows twice the uncertainty.</dd>
<dt>Coloured lines</dt><dd>The two edges of each strong band that contains [110]: {111} blue, {220} yellow, {004} green, {113} violet. They are drawn from the fitted tilt, so they should sit on the bands of the image. See <a href="#m-bands">Kikuchi bands</a>.</dd>
<dt><span class="sw" style="background:#ff5a4d"></span>Red dots and ticks (Poles)</dt><dd>All zone axes model only. The other zone axes besides the target: a red dot where a pole lies inside the view, and a red tick at the edge pointing towards each of the nearest ones beyond it (up to six, within 25° of the beam), labelled with its name and its distance from the beam. They show which other axes are close and in which direction to tilt for them. Choose one as the target in the <i>Target zone axis</i> menu. Switch them off with <i>Poles</i>.</dd>
<dt>Rings</dt><dd>Thin rings at 1°, 2°, 3°… of tilt around the beam. Two dashed rings at 2 and 4 disc radii enclose the part of the pattern that is compared with the simulation.</dd>
<dt><span class="sw" style="background:#c79bff"></span>Violet dashed ring</dt><dd>Where the <a href="#m-network">neural network</a> puts the pole, on its own and before any fit. The ring's radius is twice the network's own uncertainty; it is not drawn when the network is unsure. When it sits on the orange cross, two independent methods agree. Switch <i>Network</i> off to hide it.</dd></dl>`},

{id:'result',t:'Understanding the tilt result',k:'alpha beta sign direction correction compass apply plus minus aligned provisional which way how far',
s:'The panel shows the tilt to apply, not where the pole is. "Tilt α by +1.2°" means change the α reading by +1.2°. The compass shows the pole relative to the beam with α across and β up, and the arrow is the move. Aligned means the pole is within 0.15° of the beam. β is provisional on this stage, so test it with a small move first.',
h:`<p>The two large numbers are the <b>tilts to apply</b>: add them to the current α and β readings of the double-tilt holder. The ± value is one standard uncertainty (about 68 % confidence), explained in <a href="#m-uncertainty">How the uncertainty is calculated</a>.</p>
<p>The <b>compass</b> draws the pole relative to the beam in stage coordinates, with α across and β up. The arrow is the move that brings the pole to the centre. Its rings are in degrees.</p>
<p>The panel says <b>Aligned</b> when the pole is within 0.15° of the beam. That is the target used in the closed-loop tests of the notebook.</p>
<p class="warn"><b>β is provisional.</b> The β axis is taken as perpendicular to α. Its sign and scale have not been confirmed on this stage: in the hackathon data the β values recorded in the file names do not follow the movement of the pole. Make a first β move of about 0.5°, record a new pattern, and compare. The <a href="#m-practice">practice microscope</a> trains exactly this.</p>`},

{id:'models',t:'Two models: all zone axes or [110] only',k:'model all zone axes 110 only switch orientation notebook which model difference new old',
s:'The switch at the top chooses the model. All zone axes (the default) reads the full crystal orientation from the pattern and works for any zone axis of 10 families. [110] only is the original dictionary fit, which looks for the [110] pole within 8°. Both run in the browser.',
h:`<dl class="defs">
<dt>All zone axes</dt><dd>From <code>Kikuchi_GaAs_all_zone_axes.ipynb</code>. A master pattern covering every beam direction, a dictionary of 9,794 beam directions × 256 rotations, a neural network that narrows the search, and a fit of the full orientation. It tells you whether the pattern can be aligned, on which zone axes, and how to tilt there. The <a href="#m-orientation">Orientation</a> tab shows the result in 3D.</dd>
<dt>[110] only</dt><dd>From <code>Kikuchi_110_v2.ipynb</code>. Searches tilts within 8° of [110] and refines tilt and camera rotation. It has its own per-pattern uncertainty and neural network, and the camera-rotation search.</dd></dl>
<p>Both give the same tilt on the measured examples to within a few hundredths of a degree. Use <i>[110] only</i> for the camera-rotation search or to compare with the original submission; otherwise keep <i>All zone axes</i>. You can also tell the assistant <i>use all zone axes</i> or <i>use the [110] model</i>.</p>`},

{id:'alignable',t:'Is the pattern alignable, and on which zone axis?',k:'alignable which zone axis reachable reach holder limit target nearest choose other family 001 111 112 113 123 133 012 013 122 out of reach',
s:'With the all-zone-axes model, a pattern is alignable when a zone axis can be put on the beam without passing the holder limits (assumed ±30° in α and β; set them in Instrument settings). The panel shows the nearest reachable zone axis and the tilt to it; the menu below it lists every zone axis within reach, and you can choose any of them as the target.',
h:`<p>After a pattern is read, the app computes for each zone axis of 10 families (&lt;001&gt;, &lt;011&gt;, &lt;111&gt;, &lt;112&gt;, &lt;012&gt;, &lt;013&gt;, &lt;122&gt;, &lt;113&gt;, &lt;123&gt;, &lt;133&gt;) the exact α and β that put it on the beam, using the double-tilt geometry of the holder. An axis is <b>reachable</b> when both angles stay inside the holder limits.</p>
<dl class="defs">
<dt>Aligned</dt><dd>The target zone axis is within 0.15° of the beam.</dd>
<dt>Alignable</dt><dd>A trusted orientation, and the target is reachable. The panel gives the tilt.</dd>
<dt>Out of reach</dt><dd>The orientation is trusted, but the chosen axis (or every axis) lies beyond the holder limits.</dd>
<dt>No trusted answer / HAADF shadow</dt><dd>See <a href="#m-rejected">When a pattern is rejected</a>; tilt about 1° and record again.</dd></dl>
<p><b>Choosing the target.</b> By default the target is the nearest reachable axis. Use the <i>Target zone axis</i> menu, click an axis in the stage map of the Orientation tab, or tell the assistant <i>target &lt;112&gt;</i> or <i>align to [1 2 3]</i>. The choice is kept for the next patterns, as a family.</p>
<p>The stage reading of the pattern matters: reach is judged from where the stage is now. When the file name gives no tilt, the app assumes α = β = 0 and says so.</p>
<p>The holder limits of ±30° are an assumption, not a measured value. Set the real limits of your holder in Instrument settings.</p>`},

{id:'orientation',t:'The Orientation tab',k:'orientation tab 3d crystal atoms view euler angles inverse pole figure ipf stage map fly through along the beam band list structure visualisation',
s:'The Orientation tab shows the crystal as the beam sees it in 3D, the Euler angles and beam direction, an inverse pole figure, a stage map of every zone axis within the holder limits (click one to make it the target), and the list of Kikuchi bands in the pattern. Fly through animates the tilt to the target.',
h:`<dl class="defs">
<dt>Crystal view</dt><dd>A block of the GaAs (or AlGaAs) lattice in the measured orientation. Cyan is the electron beam, red the chosen zone axis. Drag to turn it. <i>Along the beam</i> shows the atom columns as the beam sees them; at a zone axis they line up. <i>Fly through</i> tilts the stage step by step from the current orientation to the target.</dd>
<dt>Orientation</dt><dd>Bunge Euler angles (φ₁, Φ, φ₂), the crystal direction along the beam, the nearest zone axis, the target and the stage position that puts it on the beam.</dd>
<dt>Inverse pole figure</dt><dd>The beam direction in the standard triangle [001]–[101]–[111], with the usual colour key. The ring marks this pattern; dots mark the tilt series.</dd>
<dt>Stage map</dt><dd>Every zone axis plotted at the α and β that put it on the beam, within the holder limits. The cross marks the stage now. Click an axis to make it the target.</dd>
<dt>Bands</dt><dd>Every band of the five drawn families that crosses the view, with its distance from the beam and its half-width.</dd></dl>
<p>Which side of the crystal is Ga and which is As is a convention: a Kikuchi pattern does not show the polarity.</p>`},

{id:'score',t:'Match score and when to trust it',k:'match score ncc correlation trust confidence threshold lead reliable sure certain',
s:'The match score is the correlation between your cleaned pattern and the simulated pattern at the best tilt: 1 is identical, 0 unrelated. An answer is trusted when the score is above 0.5, or above 0.35 when the best tilt also leads every other tilt at least 1.2° away by a factor of 1.15.',
h:`<p>The <b>match score</b> is the normalised cross-correlation between the cleaned pattern and the simulated pattern at the fitted tilt, over the ring between 2 and 4 beam-disc radii. 1 would be identical, 0 unrelated. The measured examples score from 0.69 to 0.86.</p>
<p>The <b>lead</b> compares the best score with the best score at any tilt at least 1.2° away. A lead close to 1 means two different tilts fit almost equally well.</p>
<p>An answer is <b>trusted</b> when the score is above 0.5, or above 0.35 with a lead of at least 1.15, and the HAADF detector does not shadow the pattern. The bar marks both limits. These are the same rules as in the notebook.</p>`},

{id:'uncertainty',t:'How the uncertainty is calculated',k:'uncertainty error sigma plus minus jackknife accuracy precision systematic confidence',
s:'The ± value combines two parts: how much the fit moves when each 60° sector of the pattern is left out in turn (a jackknife, usually 0.02–0.04°), and a systematic part of 0.01° + 0.013° per degree of distance from [110], taken from the test on simulated patterns of known tilt.',
h:`<p>Two parts are combined as the square root of the sum of squares:</p>
<ol class="steps">
<li><b>Fit repeatability.</b> The fit is repeated six times, each time leaving out one 60° sector of the pattern (a jackknife). The spread shows how well the visible bands fix the pole in each direction, including the effect of noise. On the measured examples it is 0.02–0.04°.</li>
<li><b>Network.</b> A second, independent reading: how far the <a href="#m-network">neural network</a> puts the pole from the fitted one, and its own uncertainty. It is not part of the ± value; it is a check that the fit found the right place.</li>
<li><b>Systematic part.</b> 0.01° + 0.013° for each degree between pole and beam. This line follows the errors measured on simulated patterns of known tilt (see <a href="#m-accuracy">Tested accuracy</a>). It grows with distance because one edge of a real Kikuchi band is brighter than the other, which the symmetric master pattern does not include.</li></ol>
<p>The stage α uncertainty is also divided by the α scale. Not included: stage errors, backlash and the unconfirmed β calibration.</p>`},

{id:'bands',t:'The Kikuchi bands',k:'bands lines 111 220 004 113 002 planes width colours what are kikuchi aluminium structure factor',
s:'The coloured lines are the edges of the strongest bands that contain [110]: {111}, {220}, {004} and {113}. They all cross at the pole. Each band is as wide as twice the Bragg angle, which is fixed by the crystal, so the lines also check the camera scale.',
h:`<p>Kikuchi bands come from electrons that first scatter diffusely in the crystal and then Bragg-diffract on a set of lattice planes. Every band is centred on the trace of its planes and is twice the Bragg angle wide. The bands of all planes that contain the [110] direction cross at one point, the <b>[110] pole</b>.</p>
<div class="scroll"><table id="bandTable"></table></div>
<p>The widths are fixed by the lattice parameter (5.6533 Å) and the wavelength at 300 kV (1.969 pm). If the drawn lines run parallel to the bands but sit inside or outside their edges, the camera scale in the settings is off.</p>
<p><b>{002}</b> is not drawn. In GaAs the group-III and As atoms scatter it in opposite phase, so it is almost extinct. It grows with the Al content, which is the main visible difference of AlGaAs. The fitted tilt changed by less than 0.01° between the GaAs and AlGaAs master patterns on the measured data.</p>`},

{id:'rejected',t:'When a pattern is rejected',k:'rejected refused no answer fail failed why haadf shadow detector weak bands out of range dark noisy blurry',
s:'A pattern is rejected when the HAADF detector shadows it, when the bands are too weak, when two orientations fit equally well, or (in the [110] model) when the pole lies outside the ±8° search range. The panel names the reason. Retract the detector, use a thicker area or longer exposure, or tilt closer to the zone axis.',
h:`<div class="scroll"><table class="stack"><thead><tr><th>What you see</th><th>Cause</th><th>What to do</th></tr></thead><tbody>
<tr><td>"The HAADF detector covers the bands"</td><td>The light stops sharply just outside the bright disc: the detector shadow.</td><td>Retract the HAADF detector and record again.</td></tr>
<tr><td>"No trusted answer", score below 0.35</td><td>Bands too weak or blurred: thin area, short exposure, the diffraction not in focus.</td><td>Use a thicker area, a longer exposure, check the diffraction focus.</td></tr>
<tr><td>Score fine but lead below 1.15</td><td>Two different tilts fit almost equally well.</td><td>Tilt by about 1° in any direction and record again.</td></tr>
<tr><td>All zone axes: "Two different orientations fit almost equally well"</td><td>Score above 0.45 but lead below 1.08, usually right at a symmetric zone axis such as &lt;001&gt;.</td><td>Tilt by about 1° and record again. (All zone axes accepts a score above 0.6, or above 0.45 with a lead over 1.08.)</td></tr>
<tr><td>[110] only: rejected far from the axis</td><td>The pole is beyond the ±8° search range.</td><td>Tilt towards the meeting point of the strongest bands and record again.</td></tr>
<tr><td>Bands drawn in the wrong place on a good image</td><td>Instrument settings do not match the microscope.</td><td>Check the scale and disc radius, then <i>Find camera rotation</i>.</td></tr></tbody></table></div>
<p>A refusal is deliberate. In the accuracy test, the only pattern beyond the search range (8.3°) scored 0.28 and was refused instead of getting a wrong tilt.</p>`},

{id:'practice',t:'Practice microscope',k:'practice simulator trainer simulated microscope stage pad move auto align fault backlash test move learn new sample game',
s:'The practice microscope shows simulated patterns of a tilted sample. Move α and β with the pad, take the suggested move, or let the assistant auto-align. The stage can be set to move β 4.6 times too far; the assistant then learns the real β gain from a small first move. With the all-zone-axes model the sample can also be randomly oriented, and you choose the zone-axis family to align on.',
h:`<ol class="steps">
<li>Press <i>New sample</i>. The sample starts 1.8° to 5° away from [110].</li>
<li>Move the stage with the α and β buttons, using the step size you choose, or press <i>Take suggested move</i>.</li>
<li>Each move records a new simulated pattern. The dashed trail shows where the pole has been, and the chart shows the distance after each move. The target is 0.15°.</li>
<li><i>Auto-align</i> repeats the suggested move until the sample is aligned or 12 moves have been made.</li></ol>
<p><b>Faulty β.</b> With <i>β moves 4.6× too far</i>, the stage behaves like the hackathon stage at β = 3.29°. The first β move is limited to 0.5°. The assistant compares the β movement seen in the next pattern with the one it asked for, and scales later β moves by that factor.</p>
<p>The patterns are simulated from the same master pattern with noise, and every move has a random error of about 0.03°. <i>Show true position</i> reveals where the stage really is.</p>
<p><b>All zone axes.</b> With this model, <i>Sample</i> chooses a sample near [110] or a randomly oriented one, and <i>Target</i> the zone-axis family to align on (or the nearest reachable). This is the digital twin of the notebook: the stage moves with 0.05° random error and 0.1° backlash. Each new pattern is first fitted from the orientation the last move predicts, which also settles which of two near-identical orientations is right close to a symmetric zone axis. If a pattern still cannot be read, auto-align tilts α by 1° and records again. In a test of 16 random samples, with targets from every family and half of them with the faulty β stage, all 16 reached their target in 2 to 7 moves.</p>`},

{id:'series',t:'Tilt series and stage calibration',k:'series batch many files calibration calibrate alpha axis direction scale filename csv export evaluate known tilts table',
s:'Add many patterns at once. Tilts are read from the file names, in hundredths of a degree ("FluCam CCD -077 +288.tif" is α −0.77°, β +2.88°). With at least 4 accepted patterns at one β that span more than 2° in α, the app fits the α direction and scale and can apply them to the settings.',
h:`<p>Press <i>Add files</i> and choose many FluCam images, or add the built-in examples. Each one is analysed in turn. Click a row to open that pattern in Analyse.</p>
<p><b>File names</b> must contain the stage tilt in hundredths of a degree after "FluCam", for example <code>FluCam CCD -077 +288 no haadf.tif</code> for α = −0.77° and β = +2.88°. Files without a tilt are still analysed.</p>
<p><b>Calibration</b> needs at least 4 accepted patterns recorded at the same β (within 0.03°) that span more than 2° in α. A straight line is fitted to the pole position against α:</p>
<ul><li>its direction is the α axis in the image (<i>α direction</i>);</li>
<li>its length per degree is the <i>α scale</i> (1 would be ideal);</li>
<li>each pattern is left out once and its α predicted from the others (<i>leave-one-out error</i>);</li>
<li>where the line passes the beam gives the stage α of the zone axis at that β.</li></ul>
<p><i>Apply calibration</i> copies α direction and α scale into the settings. <i>Export CSV</i> saves the table.</p>
<p>With the all-zone-axes model every row is measured against the same zone axis: the target of the first accepted pattern, followed from row to row by its family and its position on the stage. The <i>Zone axis</i> column names it.</p>`},

{id:'settings',t:'Instrument settings',k:'settings camera scale length pixel calibration disc radius rotation alpha direction search range microscope configure change defaults reset',
s:'The defaults match the hackathon FluCam data at 300 kV: scale 0.3846 nm⁻¹ per pixel, beam disc radius 30.2 px, camera rotation 171.7°, α direction 10.4°, α scale 0.961, search range 8°. On another microscope change the scale and disc radius, press Find camera rotation, then calibrate α with a tilt series.',
h:`<div class="scroll"><table class="stack"><thead><tr><th>Setting</th><th>Default</th><th>Meaning</th></tr></thead><tbody>
<tr><td>Camera scale</td><td>0.3846 nm⁻¹/px</td><td>From the scale bar of the FluCam images (20 nm⁻¹ over 52 px). At 300 kV this is 0.757 mrad per pixel.</td></tr>
<tr><td>Beam disc radius</td><td>30.2 px</td><td>Radius of the bright central disc. The fit uses the ring from 2 to 4 times this radius.</td></tr>
<tr><td>Camera rotation</td><td>171.7°</td><td>Angle between the camera image and the crystal. <i>Find camera rotation</i> tries 0° to 177° in 3° steps on the current pattern, which takes several seconds. Use a clear pattern close to the axis.</td></tr>
<tr><td>α direction</td><td>10.4°</td><td>Direction of the α tilt axis in the image, from the image vertical. From a tilt series.</td></tr>
<tr><td>α scale</td><td>0.961</td><td>Pole movement per degree of stage α. From a tilt series.</td></tr>
<tr><td>Search range</td><td>8°</td><td>Largest distance from [110] that is searched. The master pattern supplied with the app limits it to 8°.</td></tr>
<tr><td>Search method</td><td>Full search</td><td><i>Full dictionary search, checked by the network</i>: every tilt in the range is tried; the network's guess is shown beside it. <i>Network first</i>: as in the notebook, the network's guess limits the search to 1.6° around it, which reaches 9.5°; the full search is used when the network is unsure or the local match is below 0.5. See <a href="#m-network">Neural network</a>.</td></tr></tbody></table></div>
<p>Settings are remembered in this browser. <i>Reset</i> restores the defaults.</p>`},

{id:'assistant',t:'Talking to the assistant',k:'assistant chat bot ai commands questions ask talk what can you do help offline scope outside unknown did you mean',
s:'The assistant has two modes, chosen above the chat. Offline (the default) runs entirely in this browser without internet or an AI model: it matches what you type to known questions and commands, reads the current result, and searches this manual. Type help, or press the "What can I ask?" chip, for everything it understands. Outside this app it says so instead of guessing. The Claude agent understands free questions and can operate the app; it needs internet and an API key.',
h:`<p>Choose who answers with the switch above the chat: <b>Offline</b> or <b>Claude agent</b>. The offline assistant runs entirely in this browser, with no internet connection and no AI model. It recognises questions and commands from their words, answers from the current result, and otherwise finds the matching section of this manual. Its answers are scripted from the measurement. For free conversation, see <a href="#m-claude">Claude agent</a>.</p>
<p><b>Finding out what to type.</b> Type <b>help</b>, or press <b>What can I ask?</b>, the last of the suggestion chips under the chat. The other chips change with what is on screen, and the input box cycles through example phrases.</p>
<p><b>What it does not know.</b> The offline assistant only knows this app, the current result and this manual. For anything else it says so instead of guessing: for example the weather, materials properties such as the band gap, other materials than GaAs and AlGaAs, or other microscope alignments such as the condenser aperture or the stigmators. When a message is too vague, such as one word, it offers the closest questions and manual sections as buttons. If the Claude agent is set up, it also offers to pass the question on.</p>
<div class="scroll"><table class="stack"><thead><tr><th>Type</th><th>It does</th></tr></thead><tbody>
<tr><td>which way do I tilt?</td><td>Gives the move for the current pattern.</td></tr>
<tr><td>how sure are you?</td><td>Explains score, lead and uncertainty.</td></tr>
<tr><td>why was it rejected?</td><td>Names the reason and the fix.</td></tr>
<tr><td>load example 3 · show the aligned example · show the HAADF example</td><td>Opens a measured example.</td></tr>
<tr><td>open my pattern</td><td>Opens the file picker.</td></tr>
<tr><td>hide bands · show rings · show the raw image</td><td>Changes the view.</td></tr>
<tr><td>go to practice · new sample · move alpha by +0.5 · take the suggested move · auto align</td><td>Drives the practice microscope.</td></tr>
<tr><td>set camera rotation to 171.7 · find the camera rotation · reset settings</td><td>Changes the instrument settings.</td></tr>
<tr><td>save the report · copy the result</td><td>Exports the current result.</td></tr>
<tr><td>what is a zone axis? · how does it work? · how accurate is it?</td><td>Answers from this manual.</td></tr>
<tr><td>help · what can I ask?</td><td>Lists everything it understands.</td></tr></tbody></table></div>`},

{id:'claude',t:'Claude agent',k:'claude agent ai llm anthropic api key online internet bridge sign in login model opus sonnet haiku effort tokens cost privacy approve',
s:'Switch the chat to "Claude agent" for free conversation. Claude sees the current result, can look at the pattern view and operates the app with tools: it opens examples, changes overlays, drives the practice microscope, runs the tilt series and saves files. Settings changes wait for your approval. It needs internet and a Claude API key, or the local bridge, which uses the Claude sign-in of your computer. Messages, the app state and the pattern view are sent to Anthropic; your files are not.',
h:`<p>The Claude agent is an optional second mode of the chat. It understands free questions ("is this pattern good enough to trust?", "align the practice sample and tell me how many moves it took", "compare examples 4 and 5") and works with the app through tools, much as you would with the mouse. Every number it gives comes from the analysis of this app, not from its own estimate.</p>
<h3>Set it up</h3>
<ol class="steps">
<li>Click <b>Claude agent</b> above the chat, or <b>Claude settings</b>.</li>
<li>Paste a Claude API key, made in the Claude Console under API keys. The key is kept only until the tab is closed, unless you tick <b>Remember</b>. It is sent only to the Claude API.</li>
<li>Choose the model and the effort. Claude Opus 5.5 at medium effort is the default; lower effort answers faster and uses fewer tokens.</li></ol>
<p>Without a key in the browser: start the <b>local bridge</b> and open the page it serves. The bridge uses the Claude sign-in of your computer (<code>ant auth login</code>, or the <code>ANTHROPIC_API_KEY</code> variable), so the key never reaches the browser. Use it too if your browser blocks requests from a page opened as a file.</p>
<pre>cd gui/agent
npm install
node bridge.mjs          then open http://127.0.0.1:8787</pre>
<h3>What it can do</h3>
<div class="scroll"><table class="stack"><thead><tr><th>Tool</th><th>It does</th><th>Asks you first</th></tr></thead><tbody>
<tr><td>Read the state · look at the pattern</td><td>Reads the result, settings, practice and series; sees the pattern view as an image.</td><td>no</td></tr>
<tr><td>Examples · overlays · views · manual</td><td>Opens an example, shows or hides bands, labels, rings and the raw image, switches views, opens a manual section.</td><td>no</td></tr>
<tr><td>Practice microscope</td><td>New sample (with a faulty β stage if asked), moves the stage, takes the suggested move until aligned.</td><td>no</td></tr>
<tr><td>Tilt series · export</td><td>Adds the examples, reports the calibration, saves the report or the CSV.</td><td>no</td></tr>
<tr><td>Settings</td><td>Changes one setting or the search method, resets them, searches the camera rotation, applies the α calibration.</td><td><b>yes</b></td></tr>
<tr><td>Your files</td><td>Shows a button for you to choose a file. It cannot open files itself.</td><td>you choose</td></tr></tbody></table></div>
<p>It cannot move the real microscope: for the real stage it gives advice, with the same β caution as the result panel. <b>Stop</b> ends a running answer; actions already taken stay done.</p>
<h3>Privacy and cost</h3>
<ul><li>Sent to Anthropic: your messages, the app state (result, settings, file names) and, when Claude looks at it, the pattern view as an image. Your image files are not sent.</li>
<li>Each answer is billed to the Claude account of the key, in tokens. The chat header and Claude settings show the tokens used in this session. The manual and the tool list are cached between requests, which makes later questions cheaper.</li>
<li>If Claude declines a request, a fallback model may answer it; if the API cannot be reached, every error message offers <b>Answer offline</b>.</li></ul>`},

{id:'method',t:'How the analysis works',k:'method algorithm pipeline dictionary indexing how does it work simulation abtem master pattern nelder mead fit neural network cnn notebook atomsk orix',
s:'The app fits a circle to the beam, cleans the pattern, compares the ring between 2 and 4 disc radii with simulated patterns at about 1,300 tilts on a 0.4° grid (dictionary indexing), then refines tilt and camera rotation with a simplex fit. The simulated master pattern comes from abTEM multislice calculations of GaAs with thermal vibrations at 300 kV.',
h:`<ol class="steps">
<li><b>Beam.</b> A circle is fitted to the edge of the bright disc. Its centre is the beam direction.</li>
<li><b>Clean-up.</b> Log scale, radial background removed, contrast equalised, high-pass filtered.</li>
<li><b>Dictionary search.</b> The ring between 2 and 4 disc radii is compared with the simulated pattern at every tilt on a 0.4° grid within the search range, about 1,300 tilts.</li>
<li><b>Refinement.</b> Tilt and camera rotation are refined with a simplex (Nelder–Mead) fit on a finer pixel grid.</li>
<li><b>Checks.</b> Match score, lead and HAADF shadow decide whether the answer is trusted.</li>
<li><b>Stage.</b> The tilt in the camera frame is turned into stage α and β with the α direction and scale.</li>
<li><b>Uncertainty.</b> The jackknife and the systematic part are combined.</li></ol>
<p>The <b>master pattern</b> holds the Kikuchi intensity for every direction within 15.6° of [110]. It was made with abTEM: multislice through a 48 nm GaAs crystal built with Atomsk, with frozen-phonon thermal vibrations at 300 kV, and the Bragg beams removed so that only the diffuse Kikuchi intensity remains.</p>
<p>The <b>notebook</b> (<code>Kikuchi_110_v2.ipynb</code>) runs the full pipeline: building the GaAs and AlGaAs crystals and their structure factors, the abTEM simulations, a dictionary of 78,780 simulated patterns (tilts × 60 camera rotations), a small neural network trained only on simulated patterns that reads the tilt and its uncertainty directly, the accuracy test, the stage calibration, a crystallographic check with orix and a closed-loop alignment in a simulated microscope. This app runs the same dictionary search and fit, and the same trained neural network (see <a href="#m-network">Neural network</a>).</p>
<h3>All zone axes</h3>
<p>The all-zone-axes model (<code>Kikuchi_GaAs_all_zone_axes.ipynb</code>) works on the whole sphere of beam directions. Its master pattern is stitched from seven abTEM patches around &lt;001&gt;, &lt;103&gt;, &lt;110&gt;, &lt;111&gt;, &lt;112&gt;, &lt;113&gt; and &lt;123&gt; and stored for the symmetry unit. Each pattern is read in 12 rings around the beam and compared, by Fourier transform along each ring, with 9,794 beam directions at all 256 in-plane rotations. A ring-convolution network picks the 12 most likely of 275 coarse directions first, which narrows the search; if that answer is not trusted, the full search runs. The best candidates and their twins (60° about &lt;111&gt;) are then refined with a simplex fit of the full orientation. Four refits, each leaving out a quarter of the pattern, give the uncertainty. The tilt to each zone axis comes from the exact double-tilt geometry of the holder.</p>`},

{id:'network',t:'Neural network',k:'neural network cnn machine learning ml deep learning model guess second opinion trained simulated kikuchi_cnn weights onnx export browser search method network first',
s:'The neural network of the notebook runs in this app. From the ring between 2 and 4 disc radii it reads the pole position and its own uncertainty in about 0.1 s, without any search. It is shown as a violet dashed ring and in the result panel as its distance from the fit. On 35 simulated test patterns of known tilt it was within 0.38° (median 0.16°); followed by a local fit it is as accurate as the full search and reaches 9.5°.',
h:`<p>The notebook trains a small convolutional network (5 convolution layers and 2 dense layers, 0.9 million parameters) only on simulated patterns. It mixes GaAs and AlGaAs master patterns and varies band strength, noise, background, beam position and camera length. It reads the pole position in the camera frame and its own uncertainty directly from one pattern. This app runs exactly that trained network (<code>kikuchi_cnn.pt</code>) in the browser: the weights are stored in the page at 16-bit precision, which changes its answer by less than 0.001°.</p>
<h3>Where you see it</h3>
<ul><li><b>Violet dashed ring</b> on the pattern: the network's guess, with twice its uncertainty as radius.</li>
<li><b>Network</b> in the result panel: how far the guess is from the fitted pole ("0.11° off"), and the network's uncertainty. A pattern that the network finds hard, such as one under the HAADF detector, is marked <i>unsure</i> and gets no ring.</li>
<li><b>Search method</b> in the instrument settings: <i>Network first</i> uses the guess to search only 1.6° around it, as in the notebook.</li></ul>
<h3>How well it does</h3>
<p>On the 36 simulated abTEM test patterns of known tilt (see <a href="#m-accuracy">Tested accuracy</a>), in this app's engine:</p>
<div class="scroll"><table><thead><tr><th>Method</th><th class="n">Median error</th><th class="n">Worst error</th><th class="n">Patterns found</th></tr></thead><tbody>
<tr><td>Network alone</td><td class="n">0.16°</td><td class="n">0.38°</td><td class="n">36 of 36</td></tr>
<tr><td>Network, then local fit</td><td class="n">0.06°</td><td class="n">0.11°</td><td class="n">36 of 36</td></tr>
<tr><td>Full dictionary search</td><td class="n">0.06°</td><td class="n">0.11°</td><td class="n">35 of 36</td></tr></tbody></table></div>
<p>The network alone is good enough for a first coarse move. Followed by the local fit it gives the same answer as the full search on every pattern inside 8°, and it also found the pattern 8.3° away (error 0.08°) that lies beyond the full search's range. On the six trusted measured examples it is 0.04° to 0.28° from the fit.</p>
<p>The network was trained at the hackathon camera scale, disc radius and camera rotation. With very different settings its guess gets worse; the uncertainty it reports and the distance from the fit show this, and the full search remains the default.</p>`},

{id:'accuracy',t:'Tested accuracy',k:'accuracy accurate test benchmark error validation precision known tilt how good results evaluation',
s:'On 36 simulated abTEM patterns of known tilt that were not used to make the master pattern, this app found the pole within 0.11° for all 35 inside the 8° search range (median error about 0.06°). The one at 8.3° was refused instead of getting a wrong answer. The error grows with distance from the axis.',
h:`<p>The test uses 36 abTEM patterns with known tilt (16 GaAs, 20 AlGaAs) made with separate thermal vibrations and never used for the master pattern. As in the notebook, each was given a bright beam disc and noise, then analysed by this app's own engine.</p>
<div id="benchBars" class="bars"></div>
<p id="benchSum"></p>
<p>The fit uses the GaAs master pattern for both crystals; AlGaAs patterns are found as accurately as GaAs ones.</p>
<h3>All zone axes</h3>
<p>On the notebook's 56 held-out abTEM patterns (8 each around &lt;001&gt;, &lt;103&gt;, &lt;110&gt;, &lt;111&gt;, &lt;112&gt;, &lt;113&gt; and &lt;123&gt;, up to 4° from the axis), this app's engine accepted 53 and got none wrong. The beam-direction error was 0.023° in the median and 0.177° at most; the network alone was 1.4° off in the median. The uncertainty it reports was 0.019° in the median, and the true error was below twice the reported one for 75% of the patterns. These are the notebook's own figures to within 0.001°.</p>`},

{id:'limits',t:'Known limits',k:'limits limitations caveats assumptions provisional not validated',
s:'β is provisional because the recorded β values do not match the pole movement; the Al content (x = 0.3) and layer thickness (48 nm) are assumed; the practice microscope is a simulation; the holder limits (±30°) are assumed; the [110] model works near [110] only; the offline assistant is scripted, and the Claude agent needs internet and an API key.',
h:`<ul>
<li><b>β is provisional.</b> The recorded β values of the hackathon data do not follow the pole movement, so the β sign and scale are not confirmed.</li>
<li>The Al content (x = 0.3) and the thickness (48 nm) of the simulated layers are assumed.</li>
<li>The practice microscope and the closed loop of the notebook are simulations. No real stage is moved.</li>
<li>The [110] model's master pattern covers GaAs and AlGaAs near [110], within 8° in this app. The all-zone-axes model covers every direction, but was trained and tested on GaAs patches near seven zone-axis families, within 4° of the axis.</li>
<li>The holder limits of ±30° in α and β are an assumption; set your holder's limits in Instrument settings. Reach is judged from the stage reading in the file name, or from α = β = 0 when there is none.</li>
<li>Close to a symmetric zone axis (such as &lt;001&gt;) two orientations can fit equally well, and a single pattern is then rejected. Tilting by about 1° settles it; the practice microscope uses the known stage move for this.</li>
<li>The neural network was trained only on simulated patterns at the hackathon camera settings. It is shown beside the fit; by default the answer comes from the full search.</li>
<li>The offline assistant is scripted. It does not understand everything and says so when it is unsure.</li>
<li>The Claude agent needs internet and a Claude API key or the local bridge, and costs tokens. It can still misread a question; its numbers come from the app's analysis, so check them in the result panel.</li></ul>`},

{id:'files',t:'Files and formats',k:'file format tiff tif png jpeg jpg upload open size compressed privacy offline internet data pipeline sources npz pt weights master v2 rebuild build',
s:'Use uncompressed 8-, 16- or 32-bit TIFF, or PNG or JPEG, at least 240 pixels wide. A tall image is cut to a square from the top, which drops the scale-bar strip. Files are read in the browser and never leave the computer; the app works without internet. Only the optional Claude agent sends data out: your messages, the app state and the pattern view.',
h:`<ul>
<li>Uncompressed TIFF with 8, 16 or 32 bits per pixel, or PNG or JPEG. Save a compressed TIFF again without compression.</li>
<li>At least 240 pixels in each direction. A tall image is cut to a square from the top, which drops the scale-bar strip of FluCam exports.</li>
<li>The beam disc is found automatically. A 320-pixel square around it is analysed.</li>
<li>Files are read in the browser and never leave the computer. The app works without internet; only the typeface needs a connection and falls back to the system font.</li>
<li>The optional <a href="#m-claude">Claude agent</a> sends your messages, the app state (including file names) and, when it looks, the pattern view to Anthropic. The image files themselves are not sent.</li></ul>
<h3>Pipeline files</h3>
${typeof SOURCES!=='undefined'?`<p>This copy was built on ${SOURCES.built} from the notebook's files: master pattern <code>${SOURCES.masters}</code> (${SOURCES.master_key}), neural network <code>${SOURCES.network}</code>, and accuracy figures measured on <code>${SOURCES.test_patterns}</code>.${SOURCES.axes_patches?` The all-zone-axes model comes from <code>${SOURCES.axes_patches}</code> and <code>${SOURCES.axes_network}</code>, with accuracy figures measured on <code>${SOURCES.axes_test_patterns}</code>.`:""}</p>`:''}
<p>To build the studio from other pipeline files, for example after retraining the network or simulating new master patterns, name them in <code>gui/sources.json</code> and run <code>python gui/build.py</code>. Changed files are exported into the page; add <code>--check</code> to measure the accuracy again on the test patterns.</p>`},

{id:'glossary',t:'Glossary',k:'glossary definitions what is meaning zone axis pole kikuchi alpha beta haadf flucam master pattern dictionary backlash camera length',
s:'Short definitions: Kikuchi pattern, zone axis, pole, α and β, HAADF detector, FluCam, master pattern, dictionary indexing, match score, backlash.',
h:`<dl class="defs">
<dt>Kikuchi pattern</dt><dd>Bands and lines in a diffraction pattern from electrons that scatter diffusely and then Bragg-diffract. The bands are fixed to the crystal, so they move when the crystal tilts.</dd>
<dt>Zone axis</dt><dd>A crystal direction shared by several sets of lattice planes, such as [110], [001] or [112]. Looking along it, atom columns line up, which high-resolution STEM needs.</dd>
<dt>Pole</dt><dd>The point in the pattern where the bands of a zone axis cross.</dd>
<dt>α and β</dt><dd>The two tilt axes of a double-tilt holder. α tilts the whole rod, β tilts the cradle inside it.</dd>
<dt>HAADF detector</dt><dd>High-angle annular dark-field detector. When inserted, it can shadow the pattern just outside the beam disc.</dd>
<dt>FluCam</dt><dd>The camera that views the fluorescent screen. Its images are the input here.</dd>
<dt>Master pattern</dt><dd>Simulated Kikuchi intensity for every direction around [110], from which a pattern at any tilt is cut out.</dd>
<dt>Dictionary indexing</dt><dd>Comparing a measured pattern with simulated patterns at many tilts and keeping the best.</dd>
<dt>Backlash</dt><dd>Motion lost when a stage axis reverses direction.</dd>
<dt>Euler angles</dt><dd>Three rotations (φ₁, Φ, φ₂, Bunge convention) that turn the sample frame into the crystal frame; together they give the full orientation.</dd>
<dt>Inverse pole figure</dt><dd>A map of which crystal direction lies along the beam, folded into the standard triangle [001]–[101]–[111].</dd>
<dt>Holder limits</dt><dd>The largest α and β the double-tilt holder can reach.</dd></dl>`}
];
