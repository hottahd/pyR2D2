import os
import zipfile
from pathlib import Path

import numpy as np

import pyR2D2


def _format_steps(steps, limit=6):
    """Sorted numbers as ranges: ``[151, 152, ..., 510]`` -> ``"151-510"``."""
    ranges = []
    for n in steps:
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])
    text = [f"{a}" if a == b else f"{a}-{b}" for a, b in ranges]
    if len(text) > limit:
        text = text[: limit // 2] + ["..."] + text[-(limit // 2):]
    return ", ".join(text)


class Data:
    """
    Class for managing R2D2 data

    Notes
    -----
    ``help(d.qt)`` (or ``d.qt?`` in IPython) shows how to read and which variables appear.

    **Output format.**
    The format is detected automatically: when ``<datadir>/param/format.toml`` says
    ``format = "compressed"`` (R2D2plus DEC-576) the readers below read the new files
    with the same arguments, attribute names and array shapes, and compute ``pr``,
    ``te``, ``op`` from ``ro``, ``se`` with ``param/eos_table.tbl`` (not stored in that
    format). ``d.p.output_format`` is ``"legacy"`` or ``"compressed"``.
    See :py:mod:`pyR2D2.data_io.compressed`.

    Attributes
    ----------
    p : pyR2D2.Parameters
        Run parameters and grids (``x, y, z, nx, ...``); also reachable directly as
        ``d.x``, ``d.nx``, ... (attribute lookup falls through to ``d.p``).
    qf : pyR2D2.FullData
        Full 3D data (``remap/qq``).
        ``d.qf.read(n)`` -> ``d.qf.ro, vx, vy, vz, bx, by, bz, se, pr, te, op``
    qx : pyR2D2.XSelect
        2D plane at a given x.
        ``d.qx.read(xs, n)`` -> ``d.qx.ro, vx, vy, vz, bx, by, bz, se, ...``
    qz : pyR2D2.ZSelect
        2D plane at a given z.
        ``d.qz.read(zs, n)`` -> ``d.qz.ro, vx, ...``
    qm : pyR2D2.MPIRegion
        3D data of one remap MPI region.
        ``d.qm.read(ixrt, n)`` -> ``d.qm.ro, ...``
    qr : pyR2D2.RestrictedData
        3D data inside a sub-volume.
        ``d.qr.read(n, keys, x0=..., x1=..., ...)`` -> ``d.qr.ro, ...``
    qt : pyR2D2.OpticalDepth
        2D data on optical-depth surfaces (tau = 1, 0.1, 0.01).
        ``d.qt.read(n)`` -> ``d.qt.rt, he, fr, ro, se, vx, ...``
        (``ro`` at tau=1, ``ro01`` at 0.1, ``ro001`` at 0.01, and so on; the emergent intensity
        is ``rt`` only, ``rt01`` and ``rt001`` are zero; multigroup ``rt1, rt2, ...``).
        ``ro, se, pr, te`` are total values here, perturbations in the other readers.
    vc : pyR2D2.OnTheFly
        On-the-fly means, RMS, correlations and xy/xz cuts (``remap/vl``).
        ``d.vc.read(n)`` -> ``d.vc.rom, sem, serms, se_xz, bx_xy, ...``
        (``n`` は ``nd_vl`` の番号。出力の間隔が 4 つでないランでは ``nd`` と同じ);
        ``d.vc.etm`` (R2D2plus only) は ``read`` が一緒に読む
    qs : pyR2D2.Slice
        2D slice output (``slice/``).
        ``d.qs.read(n_slice, direc, n)`` -> ``d.qs.ro, vx, ..., pr, te``
        (``n`` は ``nd_slice`` の番号。出力の間隔が 4 つでないランでは ``nd_tau`` と同じ)
    q2 : pyR2D2.TwoDimension
        Full data of a 2D run (2D runs only).
        ``d.q2.read(n)`` -> ``d.q2.ro, d.q2.tu, ...``
    ms : pyR2D2.ModelS
        Model S based stratification.  ``d.ms.read()``
    qp : pyR2D2.Previous
        Raw state just before step n (prev).  ``d.qp.read(n, n_prev)``
    qa : pyR2D2.After
        Raw state just after step n (aftr).  ``d.qa.read(n, n_aftr)``
    time : float
        Time at a selected step. See :meth:`pyR2D2.Data.time_read`
    qc : numpy.ndarray, float
        3D checkpoint data. See :meth:`pyR2D2.Data.qc_read`
    sync : pyR2D2.Sync
    eos : pyR2D2.cpp_util.EOS
    yinyang : pyR2D2.cpp_util.YinYang
    """

    def __init__(self, datadir, verbose=False, self_old=None):
        """
        Initialize pyR2D2.Data
        """
        self.datadir = Path(datadir)
        self.p = pyR2D2.Parameters(self)
        self.qx = pyR2D2.XSelect(self)
        self.qz = pyR2D2.ZSelect(self)
        self.qm = pyR2D2.MPIRegion(self)
        self.qf = pyR2D2.FullData(self)
        self.qr = pyR2D2.RestrictedData(self)
        self.qt = pyR2D2.OpticalDepth(self)
        self.vc = pyR2D2.OnTheFly(self)
        self.qs = pyR2D2.Slice(self)
        self.q2 = pyR2D2.TwoDimension(self)
        self.ms = pyR2D2.ModelS(self)
        self.time = None
        self.qc = None
        self.qp = pyR2D2.Previous(self)
        self.qa = pyR2D2.After(self)
        self.sync = pyR2D2.Sync(self)

        if verbose:
            self.summary()

        # 台帳 (r2d2plus-ledger) へ未送信の変更があれば 1 行だけ知らせる。
        # R2D2plus のラン (run_summary.toml がある) だけ。失敗しても黙る。
        try:
            from .ledger import unsent_hint

            hint = unsent_hint(self.datadir)
            if hint:
                print(hint)
        except Exception:
            pass

        eosdir = self.datadir.parent / "input_data"
        # 新出力形式 (R2D2plus DEC-576) は param/eos_table.tbl を Parameters が読んでいる
        compressed_with_table = self.p.output_format == "compressed" and hasattr(
            self.p, "log_ro_e"
        )
        if (eosdir / "eos_table_sero.npz").exists() or compressed_with_table:
            self.eos = pyR2D2.cpp_util.EOS(
                self.log_ro_e.astype(np.float32),
                self.se_e.astype(np.float32),
                self.log_pr_e.astype(np.float32),
                self.log_en_e.astype(np.float32),
                self.log_te_e.astype(np.float32),
                self.log_op_e.astype(np.float32),
            )

        if self.p.geometry == "YinYang":
            self.yinyang = pyR2D2.cpp_util.YinYang(
                self.p.yg_yy,
                self.p.zg_yy,
                self.p.y,
                self.p.z,
            )

    def __getattr__(self, name):
        """
        When an attribute is not found in pyR2D2.Data, it is searched in pyR2D2.Data.p
        """
        if hasattr(self.p, name):
            attr = getattr(self.p, name)
            return attr

        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def zip_time(self, remove_original=False):
        """
        Archive datadir/time into datadir/time.zip.

        Existing entries in time.zip are skipped.
        Newly added files under time/ are appended.

        Parameters
        ----------
        remove_original : bool, optional
            If True, remove the original files after archiving. Default is False.
        """
        src = self.datadir / "time"
        dst = self.datadir / "time.zip"

        if not src.exists():
            raise FileNotFoundError(f"{src} does not exist")

        # Files are only deleted after the zip archive below is fully closed
        # (its central directory flushed to disk), so a crash or kill
        # partway through archiving cannot delete originals that were never
        # actually persisted in a readable zip.
        pending_removal = []

        # zipfile.ZIP_STORED is used to avoid compression, which can be slow for many small files.
        # allowZip64=True is used to support large zip files.
        with zipfile.ZipFile(
            dst, "a", compression=zipfile.ZIP_STORED, allowZip64=True
        ) as zf:
            # set is used to avoid duplicate entries in the zip file
            existing = set(zf.namelist())

            for p in src.rglob("*"):
                # Skip directories and non-files
                if not p.is_file():
                    continue

                # Create a relative path for the archive name
                arcname = str(p.relative_to(self.datadir))

                # Skip if the file already exists in the zip archive
                if arcname not in existing:
                    zf.write(p, arcname)
                    existing.add(arcname)

                if remove_original:
                    pending_removal.append(p)

        for p in pending_removal:
            os.remove(p)

    # 時刻のディレクトリ (data/time/<族>)。出力の間隔が 4 つでないラン (output_cadence = 1) では
    # vl は 3D と、slice は tau と同じ時刻を使う
    TIME_FAMILIES = ("mhd", "vl", "tau", "slice")

    def _time_family(self, kind, tau=False):
        if kind is None:
            kind = "tau" if tau else "mhd"
        if kind == "qq":
            kind = "mhd"
        if kind not in self.TIME_FAMILIES:
            raise ValueError(f"kind must be one of {self.TIME_FAMILIES} (or 'qq'), not {kind!r}")
        if getattr(self.p, "output_cadence", 1) < 2:
            kind = {"vl": "mhd", "slice": "tau"}.get(kind, kind)
        return kind

    def time_read(self, n, tau=False, verbose=True, use_zip=False, kind=None):
        """
        Reads time at a selected time step [s]
        The time is returned and also stored in ``d.time``

        Parameters
        ----------
        n : int
            selected time step for data
        tau : bool
            if True time for optical depth (high cadence). Same as ``kind="tau"``
        verbose: bool
            if True, print a message indicating that the time has been stored in ``d.time``
        use_zip: bool
            if True, read time from time.zip instead of the original files
            if False, read from the original file if it exists; otherwise, fall back to time.zip.
        kind : str, optional
            ``"mhd"`` (or ``"qq"``, 3D, number ``nd``), ``"vl"`` (``nd_vl``), ``"tau"`` (``nd_tau``)
            or ``"slice"`` (``nd_slice``). Runs with one output interval per family (R2D2plus
            ``output_cadence = 2``) keep the time of each in ``time/<kind>``; older runs use
            ``time/mhd`` for vl and ``time/tau`` for slice.

        Returns
        -------
        time : float
            time at a selected time step [s]
        """

        subdir = self._time_family(kind, tau)
        filename = f"t.dac.{n:08d}"

        filepath = self.datadir / "time" / subdir / filename

        if not filepath.exists() or use_zip:
            zippath = self.datadir / "time.zip"
            if not zippath.is_file():
                self._raise_no_time(n, subdir, use_zip)

            with zipfile.ZipFile(zippath, "r") as zf:
                # zip_time は time/<族>/…、r2d2plus-archive (2026-10-31 まで) は <族>/… で入れた
                names = set(zf.namelist())
                arcname = f"time/{subdir}/{filename}"
                if arcname not in names and f"{subdir}/{filename}" in names:
                    arcname = f"{subdir}/{filename}"
                if arcname not in names:
                    self._raise_no_time(n, subdir, use_zip)
                data = zf.read(arcname)
                self.time = np.frombuffer(
                    data,
                    dtype=self.endian + "d",
                    count=1,
                )[0]
        else:
            with open(filepath, "rb") as f:
                self.time = np.fromfile(f, self.endian + "d", 1)[0]

        if verbose:
            print("### time is stored in d.time ###")

        return self.time

    def _raise_no_time(self, n, family, use_zip=False):
        """No time file for number ``n``: say which numbers the run has (imai, 2026-11-10).

        A branched run starts at the number after the branch (e.g. 151), so ``time_read(150)``
        asked for an output this run does not have; it is not a missing ``time.zip``.
        """
        from .pack.pack import time_steps

        steps = sorted(time_steps(self.datadir, family))
        where = f"{self.datadir / 'time.zip'}" if use_zip else f"{self.datadir / 'time' / family} or time.zip"
        if not steps:
            msg = f"No time files for {family!r} in {where}; this run has no {family} output."
        else:
            msg = (f"Output {n} ({family}) is not in this run: it has {family} outputs "
                   f"{_format_steps(steps)} ({len(steps)} in all; looked in {where}).")
            if n < steps[0]:
                msg += (f" A run that branched from another one starts at {steps[0]};"
                        " earlier outputs are in the parent run.")
        raise FileNotFoundError(msg)

    def time_steps(self, kind="mhd"):
        """
        Numbers with a time file for ``kind`` (``time/<kind>`` and ``time.zip``), sorted

        Parameters
        ----------
        kind : str
            ``"mhd"`` (or ``"qq"``), ``"vl"``, ``"tau"`` or ``"slice"`` (see :meth:`time_read`)

        Returns
        -------
        steps : list of int
        """
        from .pack.pack import time_steps

        return sorted(time_steps(self.datadir, self._time_family(kind)))

    def times(self, kind="mhd", steps=None):
        """
        Times of ``steps`` (default: all numbers with a time file) for ``kind``

        Use this instead of ``dtout * n``: the output interval can change within a run, and
        each family has its own interval in runs with R2D2plus ``output_cadence = 2``.

        Returns
        -------
        steps : numpy.ndarray, int
        t : numpy.ndarray, float
            time [s]
        """
        if steps is None:
            steps = self.time_steps(kind)
        steps = np.asarray(list(steps), dtype=int)
        t = np.array([self.time_read(int(n), verbose=False, kind=kind) for n in steps], dtype=float)
        return steps, t

    def three_d_every_values(self):
        """``three_d_every`` of each segment (``param/runs/*/run.toml``, in order). Empty for runs without them."""
        import tomllib

        values = []
        runs = self.datadir / "param" / "runs"
        if not runs.is_dir():
            return values
        for seg in sorted(runs.iterdir()):
            path = seg / "run.toml"
            if not path.is_file():
                continue
            try:
                with open(path, "rb") as f:
                    out = tomllib.load(f).get("output", {})
            except (OSError, tomllib.TOMLDecodeError):
                continue
            values.append(int(out.get("three_d_every", 1)))
        return values

    def qq_steps(self):
        """
        Numbers ``nd`` at which 3D data (``remap/qq``) was written, sorted

        R2D2plus runs counted the old way (``output_cadence = 1``) may write 3D only every
        ``three_d_every`` outputs (``[output] three_d_every`` in ``param/runs/*/run.toml``)
        while ``time/mhd`` and ``remap/vl`` are written at every ``nd``. The numbers are taken from
        the run records: ``nd % three_d_every == 0`` within each segment (a segment starts at the
        first ``nd`` after its ``resume_time`` in ``provenance.toml``). Numbers whose 3D files
        (binary, compressed or ``.zarr``/``.zarr.zip``) are present are added. In other runs every
        ``nd`` has 3D data.

        Returns
        -------
        steps : list of int
        """
        every = self._three_d_every_segments()
        if not every:
            steps = set(range(0, self.p.nd + 1))
        else:
            steps = set()
            starts = self._segment_start_nd([t for _, t in every])
            for i, (k, _) in enumerate(every):
                start = starts[i]
                end = starts[i + 1] - 1 if i + 1 < len(every) else self.p.nd
                steps.update(n for n in range(start, end + 1) if n % k == 0)
            steps.update(self._qq_steps_on_disk())
        return sorted(n for n in steps if 0 <= n <= self.p.nd)

    def _three_d_every_segments(self):
        """[(three_d_every, resume_time)] of the segments in order, or [] if every segment writes 3D every time."""
        import tomllib

        runs = self.datadir / "param" / "runs"
        if not runs.is_dir():
            return []
        out = []
        for seg in sorted(runs.iterdir()):
            try:
                with open(seg / "run.toml", "rb") as f:
                    k = int(tomllib.load(f).get("output", {}).get("three_d_every", 1))
            except (OSError, tomllib.TOMLDecodeError):
                continue
            resume = None
            try:
                with open(seg / "provenance.toml", "rb") as f:
                    resume = tomllib.load(f).get("segment", {}).get("resume_time")
            except (OSError, tomllib.TOMLDecodeError):
                pass
            out.append((k, float(resume) if resume not in (None, "") else None))
        if all(k == 1 for k, _ in out):
            return []
        return out

    def _segment_start_nd(self, resume_times):
        """First ``nd`` of each segment: 0 for a fresh start, otherwise the first ``nd`` after its resume time."""
        starts = []
        if any(rt is not None for rt in resume_times[1:]):
            steps, t = self.times("mhd")
        for i, rt in enumerate(resume_times):
            if i == 0 or rt is None:
                starts.append(0 if i == 0 else starts[-1])
                continue
            # restart は出力を書いた直後に書くので、その時刻ちょうどの nd は前の区間のもの
            # (R2D2plus time_loop.cpp、manager が確かめた。2026-10-31)。文字列と倍精度の丸めの差は同じ時刻とみなす
            later = steps[t > rt + 1e-9 * max(abs(rt), 1.0)]
            starts.append(int(later[0]) if len(later) else self.p.nd + 1)
        return starts

    def _qq_steps_on_disk(self):
        found = set()
        qq = self.datadir / "remap" / "qq"
        patterns = [
            (qq, r"qq\.dac\.(\d{8})\.\d{8}$"),
            (qq / "zarr", r"(\d{8})"),
        ]
        import re

        for root, pat in patterns:
            if not root.is_dir():
                continue
            rx = re.compile(pat)
            for name in os.listdir(root):
                m = rx.search(name)
                if m:
                    found.add(int(m.group(1)))
        # ランクの小ディレクトリの下 (remap/qq/00000/00000000/qq.{dac,z}.<nd>.00000000)
        first = qq / "00000" / "00000000"
        if first.is_dir():
            rx = re.compile(r"qq\.(?:dac|z)\.(\d{8})\.\d{8}$")
            for name in os.listdir(first):
                m = rx.search(name)
                if m:
                    found.add(int(m.group(1)))
        return found

    def qc_read(self, n, end_step=False):
        """
        Reads 3D full data for checkpoint
        The data is stored in ``d.qc``, an array of the shape ``(ixg, jxg, kxg, mtype)`` (margins included)

        Parameters
        ----------
        n : int
            A selected time step for data
        end_step : bool
            If true, checkpoint of end step is read.
        """

        step = f"{n:08d}"
        if end_step:
            if np.mod(self.nd, 2) == 0:
                step = "e"
            if np.mod(self.nd, 2) == 1:
                step = "o"

        with open(self.datadir / "qq" / f"qq.dac.{step}", "rb") as f:
            self.qc = np.fromfile(
                f, self.endian + "d", self.mtype * self.ixg * self.jxg * self.kxg
            ).reshape((self.ixg, self.jxg, self.kxg, self.mtype), order="F")
