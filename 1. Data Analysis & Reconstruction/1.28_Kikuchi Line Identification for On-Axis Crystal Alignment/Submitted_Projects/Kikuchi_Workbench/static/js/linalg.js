/* Small 3-vector and 3x3 matrix helpers. Matrices are arrays of rows; M v = matVec(M, v). */
(function (KV) {
  'use strict';

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => Math.hypot(a[0], a[1], a[2]);
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const unit = (a) => scale(a, 1 / norm(a));
  const matVec = (M, v) => [dot(M[0], v), dot(M[1], v), dot(M[2], v)];
  const transpose = (M) => [0, 1, 2].map((j) => [M[0][j], M[1][j], M[2][j]]);
  const matMul = (A, B) => {
    const Bt = transpose(B);
    return A.map((row) => Bt.map((col) => dot(row, col)));
  };
  const det = (M) => dot(M[0], cross(M[1], M[2]));
  const inv = (M) => {
    const d = det(M);
    if (Math.abs(d) < 1e-300) throw new Error('singular matrix');
    // Rows of the inverse transpose are cross products of rows, divided by the determinant.
    const c = [cross(M[1], M[2]), cross(M[2], M[0]), cross(M[0], M[1])];
    return transpose(c).map((row) => scale(row, 1 / d));
  };
  const identity = () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const rad = (deg) => (deg * Math.PI) / 180;
  const deg = (r) => (r * 180) / Math.PI;

  /* Active right-handed rotations by an angle in degrees about x, y and z. */
  function rotX(a) {
    const c = Math.cos(rad(a)), s = Math.sin(rad(a));
    return [[1, 0, 0], [0, c, -s], [0, s, c]];
  }
  function rotY(a) {
    const c = Math.cos(rad(a)), s = Math.sin(rad(a));
    return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
  }
  function rotZ(a) {
    const c = Math.cos(rad(a)), s = Math.sin(rad(a));
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
  }

  function gcd(a, b) {
    a = Math.abs(a); b = Math.abs(b);
    while (b) [a, b] = [b, a % b];
    return a;
  }

  KV.linalg = { dot, cross, norm, scale, add, sub, unit, matVec, transpose, matMul, det, inv,
    identity, rad, deg, rotX, rotY, rotZ, gcd };
})(window.KV = window.KV || {});
