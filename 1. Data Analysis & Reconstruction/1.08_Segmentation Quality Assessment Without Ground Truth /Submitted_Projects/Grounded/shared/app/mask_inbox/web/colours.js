// The colours of everything that is drawn on an image, in one place. Python reads this file too (colours() in look.py, for the pictures it makes),
// so what comes after "=" stays plain JSON, on one line each.
const COLOURS = {
  "classes": [[245, 166, 35], [46, 158, 79], [229, 56, 59], [242, 210, 27]],
  "other": [[230, 159, 0], [86, 180, 233], [0, 158, 115], [240, 228, 66], [0, 114, 178], [213, 94, 0], [204, 121, 167]],
  "one": [40, 184, 176],
  "doubt": [[255, 160, 150], [240, 78, 74], [170, 12, 24]]
};
// classes: platinum, lamella, crack, vacuum, the same as --class-1 to 4 in style.css. other: for another object, colours that everyone can tell apart.
// one: when there is only one thing to mark. doubt: the error map, from the lightest doubt (0.5) to the strongest (1). One colour or several steps
