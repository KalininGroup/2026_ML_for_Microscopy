/* CIF 1.1 reader: tokenizer, single-block parser and interpretation into a structure.
 * Handles comments, quoted values, ;-delimited text fields, '.' and '?', loops in any column
 * order, values with standard uncertainties such as 5.6533(2), and both the old
 * (_symmetry_equiv_pos_as_xyz) and new (_space_group_symop_operation_xyz) operator tags.
 * DOM-free; the text comes from a local file read in memory.
 */
(function (KV) {
  'use strict';
  const C = KV.crystal;
  const InputError = KV.InputError;

  function tokenize(text) {
    const tokens = [];
    const lines = String(text).replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n').split('\n');
    for (let n = 0; n < lines.length; n++) {
      let line = lines[n];
      if (line.startsWith(';')) {
        const start = n + 1;
        const body = [line.slice(1)];
        for (n++; n < lines.length && !lines[n].startsWith(';'); n++) body.push(lines[n]);
        if (n >= lines.length) throw new InputError(`CIF syntax error: text field starting on line ${start} is not closed by a line beginning with ';'`);
        tokens.push({ type: 'value', value: body.join('\n').trim(), line: start, quoted: true });
        line = lines[n].slice(1);
      }
      let i = 0;
      while (i < line.length) {
        const ch = line[i];
        if (ch === ' ' || ch === '\t') { i++; continue; }
        if (ch === '#') break;
        if (ch === "'" || ch === '"') {
          let j = i + 1;
          while (j < line.length && !(line[j] === ch && (j + 1 === line.length || /\s/.test(line[j + 1])))) j++;
          if (j >= line.length) throw new InputError(`CIF syntax error: unterminated quoted string on line ${n + 1}`);
          tokens.push({ type: 'value', value: line.slice(i + 1, j), line: n + 1, quoted: true });
          i = j + 1;
          continue;
        }
        let j = i;
        while (j < line.length && line[j] !== ' ' && line[j] !== '\t') j++;
        const word = line.slice(i, j);
        const lower = word.toLowerCase();
        let type = 'value';
        if (word.startsWith('_')) type = 'tag';
        else if (lower.startsWith('data_')) type = 'data';
        else if (lower === 'loop_') type = 'loop';
        else if (lower.startsWith('save_') || lower === 'global_' || lower === 'stop_') type = 'reserved';
        tokens.push({ type, value: word, line: n + 1, quoted: false });
        i = j;
      }
    }
    return tokens;
  }

  /** Parse into exactly one data block: {name, items: Map, loops: [], index: Map}. */
  function parse(text) {
    const tokens = tokenize(text);
    const blocks = [];
    let block = null;
    const define = (tag, where) => {
      if (block.index.has(tag)) throw new InputError(`CIF error: tag ${tag} appears twice (line ${where})`);
    };
    for (let i = 0; i < tokens.length; i++) {
      const tk = tokens[i];
      if (tk.type === 'data') {
        block = { name: tk.value.slice(5), items: new Map(), loops: [], index: new Map() };
        blocks.push(block);
        continue;
      }
      if (tk.type === 'reserved') throw new InputError(`CIF error: '${tk.value}' on line ${tk.line} is not supported (save frames and global blocks)`);
      if (!block) throw new InputError(`CIF error: content before the first data_ block (line ${tk.line})`);
      if (tk.type === 'loop') {
        const tags = [];
        while (i + 1 < tokens.length && tokens[i + 1].type === 'tag') tags.push(tokens[++i]);
        const values = [];
        while (i + 1 < tokens.length && tokens[i + 1].type === 'value') values.push(tokens[++i]);
        if (!tags.length) throw new InputError(`CIF error: loop_ on line ${tk.line} has no tags`);
        if (!values.length) throw new InputError(`CIF error: loop_ on line ${tk.line} (${tags[0].value}, ...) has no values`);
        if (values.length % tags.length) {
          throw new InputError(`CIF error: loop_ on line ${tk.line} (${tags.map((t) => t.value).join(', ')}) has ${values.length} values, not a multiple of its ${tags.length} tags`);
        }
        const loop = { tags: tags.map((t) => t.value.toLowerCase()), rows: [], line: tk.line };
        for (let r = 0; r < values.length; r += tags.length) loop.rows.push(values.slice(r, r + tags.length));
        loop.tags.forEach((tag, col) => { define(tag, tk.line); block.index.set(tag, { loop, col }); });
        block.loops.push(loop);
        continue;
      }
      if (tk.type === 'tag') {
        const next = tokens[i + 1];
        if (!next || next.type !== 'value') throw new InputError(`CIF error: tag ${tk.value} on line ${tk.line} has no value`);
        i++;
        const tag = tk.value.toLowerCase();
        define(tag, tk.line);
        block.items.set(tag, next);
        block.index.set(tag, { item: next });
        continue;
      }
      throw new InputError(`CIF error: unexpected value '${tk.value}' on line ${tk.line} (not preceded by a tag)`);
    }
    if (!blocks.length) throw new InputError('CIF error: no data_ block found; is this a CIF file?');
    if (blocks.length > 1) {
      throw new InputError(`CIF error: the file contains ${blocks.length} data blocks (${blocks.map((b) => 'data_' + b.name).join(', ')}); load a CIF with exactly one structure`);
    }
    return blocks[0];
  }

  /** Values of the first present tag, from a loop or a single item: {tag, tokens, loop} or null. */
  function column(block, names) {
    for (const name of names) {
      const hit = block.index.get(name);
      if (!hit) continue;
      if (hit.item) return { tag: name, tokens: [hit.item], loop: null };
      return { tag: name, tokens: hit.loop.rows.map((row) => row[hit.col]), loop: hit.loop };
    }
    return null;
  }

  const missing = (tk) => !tk || (!tk.quoted && (tk.value === '?' || tk.value === '.'));
  const NUMBER = /^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?:\((\d+)\))?$/;

  /** Number from a CIF value; a trailing standard uncertainty in parentheses is ignored. */
  function number(tk, what) {
    if (!tk) throw new InputError(`missing ${what}`);
    if (missing(tk)) throw new InputError(`${what} is '${tk.value}' (unknown or inapplicable) on line ${tk.line}`);
    const m = NUMBER.exec(tk.value);
    if (!m) throw new InputError(`invalid number '${tk.value}' for ${what} on line ${tk.line}`);
    return parseFloat(m[1]);
  }

  function single(block, names, what) {
    const col = column(block, names);
    if (!col) return null;
    if (col.tokens.length !== 1) throw new InputError(`${what} (${col.tag}) must have a single value`);
    return col.tokens[0];
  }

  /** Element of a type symbol: the symbol itself, optionally with a charge (Ga, Ga3+, As-3). */
  function elementOfType(text) {
    const m = /^([A-Za-z]{1,2})[+-]?\d*[+-]?$/.exec(String(text).trim());
    return m && C.element(m[1]);
  }

  /** Element at the start of a site label (Ga1, As_B, O1W); composite labels are not guessed. */
  function elementOfLabel(text) {
    const s = String(text).trim();
    const m = /^([A-Za-z]{1,2})/.exec(s);
    if (!m || /\/|\d\.\d+[A-Za-z]/.test(s)) return null;
    return (m[1].length === 2 && C.element(m[1])) || C.element(m[1][0]);
  }

  /** Turn a parsed block into the input of KV.crystal.buildStructure. */
  function interpret(block) {
    const notes = [];
    const cell = {};
    for (const k of ['a', 'b', 'c']) cell[k] = number(single(block, [`_cell_length_${k}`], `cell length ${k}`), `cell length ${k} (_cell_length_${k})`);
    for (const k of ['alpha', 'beta', 'gamma']) cell[k] = number(single(block, [`_cell_angle_${k}`], `cell angle ${k}`), `cell angle ${k} (_cell_angle_${k})`);

    const nameTk = single(block, ['_space_group_name_h-m_alt', '_symmetry_space_group_name_h-m'], 'space-group name');
    const numTk = single(block, ['_space_group_it_number', '_symmetry_int_tables_number'], 'space-group number');
    const sgName = missing(nameTk) ? '' : nameTk.value.trim();
    const sgNumber = missing(numTk) ? null : number(numTk, 'space-group number');

    let ops, symmetrySource, spaceGroup = sgName;
    const opCol = column(block, ['_space_group_symop_operation_xyz', '_symmetry_equiv_pos_as_xyz']);
    if (opCol && opCol.tokens.some((tk) => !missing(tk))) {
      ops = opCol.tokens.map((tk) => {
        if (missing(tk)) throw new InputError(`symmetry operator '${tk.value}' on line ${tk.line} is missing`);
        try { return C.parseSymop(tk.value); } catch (e) { throw new InputError(`${e.message} (line ${tk.line})`); }
      });
      symmetrySource = `${ops.length} operator${ops.length === 1 ? '' : 's'} listed in the CIF (${opCol.tag})`;
    } else {
      const sg = C.builtinOperators(sgName, sgNumber);
      ops = sg.ops;
      spaceGroup = sgName || sg.symbol;
      symmetrySource = `no operators in the CIF; built-in ${sg.symbol} (No. ${sg.number}), ${ops.length} operators`;
    }
    if (!spaceGroup && sgNumber) spaceGroup = `No. ${sgNumber}`;

    const fx = column(block, ['_atom_site_fract_x']), fy = column(block, ['_atom_site_fract_y']), fz = column(block, ['_atom_site_fract_z']);
    if (!fx || !fy || !fz) {
      if (column(block, ['_atom_site_cartn_x'])) throw new InputError('atom sites are given in Cartesian coordinates; fractional coordinates (_atom_site_fract_x/y/z) are required');
      throw new InputError('no atom sites: the CIF has no _atom_site_fract_x, _atom_site_fract_y and _atom_site_fract_z data');
    }
    const label = column(block, ['_atom_site_label']);
    const type = column(block, ['_atom_site_type_symbol']);
    const occ = column(block, ['_atom_site_occupancy']);
    const cols = [fx, fy, fz, label, type, occ].filter(Boolean);
    if (cols.some((c) => c.loop !== fx.loop)) throw new InputError('the _atom_site_ columns are not all in the same loop');
    if (!label && !type) throw new InputError('atom sites need _atom_site_label or _atom_site_type_symbol');

    const sites = [];
    let defaulted = 0;
    for (let r = 0; r < fx.tokens.length; r++) {
      const lab = label && !missing(label.tokens[r]) ? label.tokens[r].value : null;
      const typ = type && !missing(type.tokens[r]) ? type.tokens[r].value : null;
      const el = typ ? elementOfType(typ) : elementOfLabel(lab || '');
      const name = lab || `${el || typ}${r + 1}`;
      if (!el) throw new InputError(`cannot identify the element of atom site '${typ || lab}' (row ${r + 1}); a shared site needs one row per element, each with its occupancy`);
      const frac = [fx, fy, fz].map((c, k) => number(c.tokens[r], `fractional ${'xyz'[k]} of site ${name}`));
      let o = 1;
      if (occ && !missing(occ.tokens[r])) o = number(occ.tokens[r], `occupancy of site ${name}`);
      else defaulted++;
      if (!(o > 0 && o <= 1)) throw new InputError(`occupancy of site ${name} is ${o}; it must lie in (0, 1]`);
      sites.push({ label: name, element: el, occ: o, frac });
    }
    if (defaulted) notes.push(occ ? `Occupancy missing for ${defaulted} site(s); 1 assumed.` : 'No _atom_site_occupancy in the CIF; occupancy 1 assumed for every site.');

    const title = single(block, ['_chemical_formula_sum'], 'formula') || single(block, ['_chemical_name_common'], 'name');
    return {
      name: title && !missing(title) ? title.value.trim() : block.name || 'CIF structure',
      source: 'cif', cell, spaceGroup, ops, symmetrySource, sites, notes,
    };
  }

  /** Parse, interpret, expand and check a CIF. Throws InputError with a specific message. */
  function read(text) {
    if (!String(text).trim()) throw new InputError('the file is empty');
    return C.buildStructure(interpret(parse(text)));
  }

  KV.cif = { tokenize, parse, interpret, read, number };
})(window.KV = window.KV || {});
