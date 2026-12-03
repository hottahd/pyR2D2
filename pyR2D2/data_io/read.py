import gc
import inspect
import os
import subprocess
import textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import pyR2D2

from . import compressed as _compressed


def _zarr_zarrzip_exists(path):
    path = Path(path)
    return path.exists() or Path(str(path) + ".zip").exists()


class _BaseReader:
    """
    Base class for data readers
    """

    def _is_compressed(self):
        """R2D2plus の新出力形式 (``param/format.toml`` が ``format = "compressed"``) か。"""
        return getattr(self.data, "output_format", "legacy") == "compressed"

    def __getattr__(self, name):
        """
        When an attribute is not found in pyR2D2._BaseReader, it is searched in pyR2D2._BaseReader.data
        """
        if hasattr(self.data, name):
            attr = getattr(self.data, name)
            if not callable(attr):
                return attr
        raise AttributeError(
            f"'{self.__class__.__name__}' object has no attribute '{name}'"
        )


class _BaseRemapReader(_BaseReader):
    """
    Base class for remap data readers
    """

    def __init__(self, data):
        """
        Initialize the _BaseRemapReader

        Parameters
        ----------
        data : pyR2D2.Data
                pyR2D2.Data instance. This is used to access the attributes of pyR2D2.Data, such as x, y, z, etc.
        """

        self.data = data

        for key in self.remap_keys + self.remap_keys_add:
            self.__dict__[key] = None

    def _raw_missing(self, n, nps):
        """ランク ``nps`` の 3D の元ファイルのどれかが無いか (zip にまとめて消したステップなど)。"""
        return any(not self._get_filepath_remap_qq(n, np0).exists() for np0 in nps)

    def _load_remap_zarr(self, n, keys, i0=None, i1=None, j0=None, j1=None, k0=None, k1=None, with_attrs=False):
        """
        3D の zarr (.zarr.zip を含む) から ``keys`` の範囲を読む。

        新出力形式のランを zarr にしたもの (r2d2plus-pack) には ``pr``, ``te``, ``op`` が
        入っていないので、元のファイルを読むときと同じく ``ro``, ``se`` から計算する。
        """
        zarr_filepath = self._get_filepath_remap_zarr(n)
        if not _zarr_zarrzip_exists(zarr_filepath):
            raise FileNotFoundError(
                f"no output at n={n} (neither the binary files nor {zarr_filepath} exist)"
            )
        have = pyR2D2.zarr_util.list_vars(zarr_filepath)
        if isinstance(keys, str) and keys == "all":
            want = [k for k in self.remap_keys + self.remap_keys_add if k in have]
            if self._is_compressed():
                want += [k for k in _compressed.CompressedEOS.quantities if k not in have]
        else:
            want = [keys] if isinstance(keys, str) else list(keys)
        derived = []
        if self._is_compressed() and "ro" in have and "se" in have:
            derived = [k for k in want if k not in have and k in _compressed.CompressedEOS.quantities]
        stored = [k for k in want if k not in derived]
        names = list(dict.fromkeys(stored + (["ro", "se"] if derived else [])))
        names += [c for c in ["x", "y", "z"] if c in have]
        out = pyR2D2.zarr_util.load(
            zarr_filepath, names=names, with_attrs=with_attrs,
            i0=i0, i1=i1, j0=j0, j1=j1, k0=k0, k1=k1,
        )
        qq, params = out if with_attrs else (out, None)
        if derived:
            eos = _compressed.compressed_eos(self.data.p)
            ro, se = qq["ro"], qq["se"]
            start = 0 if i0 is None else i0
            iz = np.broadcast_to(np.arange(start, start + ro.shape[0]).reshape(-1, 1, 1), ro.shape)
            for key in derived:
                qq[key] = eos.remap(key, ro, se, iz)
            for key in ["ro", "se"]:
                if key not in want:
                    del qq[key]
        return (qq, params) if with_attrs else qq

    def _read_zarr_region(self, n, i0, i1, j0, j1, k0, k1):
        """3D の zarr から範囲を読み、属性にする (元ファイルが無いとき)。"""
        qq = self._load_remap_zarr(n, "all", i0=i0, i1=i1, j0=j0, j1=j1, k0=k0, k1=k1)
        for key, value in qq.items():
            if key not in ["x", "y", "z"]:
                self.__dict__[key] = value

    def _allocate_remap_qq(self, ijk: tuple, keys: list = None):
        """
        Allocates memory for remap/qq/ data

        Paramters
        ---------
        ijk : tuple
            size of data

        keys : list, optional
            list of keys to allocate. If None, all keys are allocated. If "all", all keys are allocated. By default None.
        """

        if keys is None:
            keys = self.remap_keys + self.remap_keys_add
        else:
            if isinstance(keys, str):
                if keys == "all":
                    keys = self.remap_keys + self.remap_keys_add
                else:
                    keys = [keys]

        for key in keys:
            if key not in self.remap_keys + self.remap_keys_add:
                raise ValueError(
                    f"key should be one of {self.remap_keys + self.remap_keys_add}, but got {key}"
                )
            memflag = True
            # check if the shape of allocated array is the same as ijk.
            # If not, allocate a new array. This is to avoid memory error when the shape of data changes.
            if self.__dict__.get(key, None) is not None:
                memflag = not self.__dict__[key].shape == ijk
            if self.__dict__.get(key, None) is None or memflag:
                self.__dict__[key] = np.empty(ijk, dtype=np.float32)

    def _dtype_remap_qq(self, np0):
        """
        returns dtype of remap/qq/

        Parameters
        ----------
        np0 : int
            MPI process number

        Returns
        -------
            dtype : np.dtype
                data type of remap/qq/
        """
        dtype = np.dtype(
            [
                (
                    "qq",
                    self.endian
                    + str(self.mtype * self.iixl[np0] * self.jjxl[np0] * self.kx)
                    + "f",
                ),
                (
                    "pr",
                    self.endian + str(self.iixl[np0] * self.jjxl[np0] * self.kx) + "f",
                ),
                (
                    "te",
                    self.endian + str(self.iixl[np0] * self.jjxl[np0] * self.kx) + "f",
                ),
                (
                    "op",
                    self.endian + str(self.iixl[np0] * self.jjxl[np0] * self.kx) + "f",
                ),
            ]
        )

        return dtype

    def _get_filepath_remap_qq(self, n, np0):
        """
        get file path of remap/qq/

        Parameters
        ----------
        n : int
            time step
        np0 : int
            MPI process number

        Returns
        -------
        filepath : pathlib.Path
            file path of remap/qq/
        """
        if self._is_compressed():
            # 新出力形式 (R2D2plus DEC-576): r2d2plus-z コンテナ
            return _compressed.format_path(
                self.datadir, self.format_info, "remap_qq", rank=int(np0), nd=n
            )
        if (self.datadir / "remap" / "qq" / "00000").is_dir():
            cnou = f"{np0//1000:05d}"
            cno = f"{np0:08d}"
            filepath = (
                self.datadir / "remap" / "qq" / cnou / cno / f"qq.dac.{n:08d}.{np0:08d}"
            )
        else:
            # directoryを分けない古いバージョン対応
            filepath = self.datadir / "remap" / "qq" / f"qq.dac.{n:08d}.{np0:08d}"
        return filepath

    def _get_filepath_remap_zarr(self, n: int):
        """
        Filepath for remap date in zarr format

        Parameters
        ----------
        n : int
            time step

        Return
        -------
        filepath : pathlib.Path
            file path of remap/qq/ in zarr format
        """

        return self.datadir / "remap" / "qq" / "zarr" / f"qq.{n:08d}.zarr"

    def _compressed_keys(self, keys_input, all_requested):
        """
        新出力形式で読む変数を決める。

        書かれていない ``ph`` は、``keys="all"`` なら黙って外し (属性は None)、
        明示的に要求されたら例外にする。``pr``, ``te``, ``op`` は計算する。
        """
        stored = self.format_info["variables"]
        out = []
        for key in keys_input:
            if key in stored or key in _compressed.CompressedEOS.quantities:
                out.append(key)
            elif all_requested:
                self.__dict__[key] = None
            else:
                raise ValueError(
                    f"'{key}' is not written in this run (R2D2plus compressed output, "
                    f"variables = {stored}); add it to [output] variables to write it"
                )
        return out

    def _read_remap_compressed(self, n, np0, keys, sl=None):
        """
        新出力形式の 1 ランク分を読み、要求された変数の dict を返す。

        各配列は従来形式と同じ ``(iixl, jjxl, kx)`` (Fortran 順) に ``sl`` を
        適用したもの。``pr``, ``te``, ``op`` は ``ro``, ``se`` から
        :py:meth:`pyR2D2.data_io.compressed.CompressedEOS.remap` で計算する。
        """
        stored = [k for k in keys if k in self.format_info["variables"]]
        derived = [k for k in keys if k not in stored]
        names = set(stored)
        if derived:
            names |= {"ro", "se"}
        _, qq = _compressed.read_r2d2plus_z(
            self._get_filepath_remap_qq(n, np0), names=names
        )
        shape = (self.iixl[np0], self.jjxl[np0], self.kx)
        if sl is None:
            sl = (slice(None),) * 3
        out = {k: qq[k][sl] for k in names}
        if derived:
            eos = _compressed.compressed_eos(self.data.p)
            iz = np.broadcast_to(
                np.arange(self.iss[np0], self.iss[np0] + shape[0]).reshape(-1, 1, 1), shape
            )[sl]
            for key in derived:
                out[key] = eos.remap(key, out["ro"], out["se"], iz)
        return {k: out[k] for k in keys}


# Attributes of the readers of remap/qq (d.qf, d.qr, d.qx, d.qz, d.qm). Appended to the class
# docstrings below, so help() and the manual show them. Attributes must stay the last section:
# napoleon takes everything up to the next known section header as an attribute (before 2026-12-03 they were added only
# after a read from zarr, and once more at every such read).
_REMAP_ATTRIBUTES = """
    Notes
    -----
    The arrays are attributes (``d.qf.ro``), not items of a dictionary. An attribute that was not
    read is ``None``. Velocity and magnetic field have no background, so they are total values.
    The same list in Japanese is in the R2D2plus manual (output_quantities).

    Attributes
    ----------
    ro : numpy.ndarray, float32
        density perturbation from ``d.p.ro0`` [g cm^-3] (see Note)
    vx : numpy.ndarray, float32
        x velocity [cm s^-1]. x is the vertical (radial) direction.
    vy : numpy.ndarray, float32
        y velocity [cm s^-1]
    vz : numpy.ndarray, float32
        z velocity [cm s^-1]
    bx : numpy.ndarray, float32
        x (vertical) magnetic field [G]
    by : numpy.ndarray, float32
        y magnetic field [G]
    bz : numpy.ndarray, float32
        z magnetic field [G]
    se : numpy.ndarray, float32
        specific entropy perturbation from ``d.p.se0`` [erg g^-1 K^-1] (see Note)
    ph : numpy.ndarray, float32
        div B cleaning variable [G cm s^-1] (not in the zarr file; not written by default in the
        compressed format, then ``None``)
    pr : numpy.ndarray, float32
        pressure perturbation from ``d.p.pr0`` [dyn cm^-2] (see Note; not in the zarr file)
    te : numpy.ndarray, float32
        temperature perturbation from ``d.p.te0`` [K] (see Note; not in the zarr file)
    op : numpy.ndarray, float32
        opacity kappa [cm^2 g^-1], the total value (not a perturbation; not in the zarr file).
        Zero in a run without the EOS table.
"""


class XSelect(_BaseRemapReader):
    """
    Class for 2D selected data at a certain x

    Usage
    -----
    ``d.qx.read(xs, n)`` reads the plane at the grid nearest to ``x = xs`` at step ``n``.
    Then use ``d.qx.ro, d.qx.vx, ...`` (see Attributes).

    Note
    ----
    In R2D2plus runs, ``ro``, ``se``, ``pr`` and ``te`` are perturbations from the background
    ``d.p.ro0``, ``d.p.se0``, ``d.p.pr0``, ``d.p.te0`` (1D in x, margins excluded), as R2D2plus
    writes them; for the compressed format, pyR2D2 computes ``pr`` and ``te`` the same way.
    The total temperature is ``d.p.te0[i] + d.qx.te``, where ``i = np.argmin(np.abs(d.p.x - xs))``
    is the x index of the plane.

    Important
    ---------
    pyR2D2.Data class can access this class as :code:`pyR2D2.Data.qx`

    """

    def read(
        self,
        xs: float,
        n: int,
        keys="all",
        zarr_flag: bool = False,
        max_workers: int = 1,
        verbose: bool = False,
    ):
        """
        Reads 2D selected data at a certain x

        Parameters
        ----------
        xs : float
            A selected x (height, [cm]) for data; the nearest grid is read
        n : int
            A selected time step for data
        keys : str, list, or tuple
            Kind of variable.
        zarr_flag : bool
            If True, read from zarr format instead of binary format
        max_workers : int
            The number of worker threads to use for reading files
        verbose : bool
            If True, print verbose output
        """

        i0 = np.argmin(np.abs(self.p.x - xs))
        ir0 = self.i2ir[i0]

        missing = False
        # check if original binary files exists
        for jr0 in range(1, self.jxr + 1):
            np0 = self.np_ijr[ir0 - 1, jr0 - 1]
            if jr0 == self.jr[np0]:
                filepath = self._get_filepath_remap_qq(n, np0)
                if not filepath.exists():
                    missing = True
                    break

        if missing and not zarr_flag:
            if verbose:
                print("Some original binary files are missing.")
                print("Trying to read from zarr file.")
            zarr_flag = True

        if zarr_flag:
            qq = self._load_remap_zarr(n, keys, i0=i0, i1=i0 + 1)
            for key in qq.keys():
                if key in ["x", "y", "z"]:
                    self.__dict__[key] = qq[key]
                else:
                    self.__dict__[key] = qq[key][0, :, :].squeeze()
        else:
            if isinstance(keys, str):
                if keys == "all":
                    keys_input = self.remap_keys + self.remap_keys_add
                else:
                    keys_input = [keys]
            elif isinstance(keys, (list, tuple)):
                keys_input = list(keys)
            else:
                raise TypeError("keys must be str, list, or tuple")

            for key in keys_input:
                if key not in self.remap_keys + self.remap_keys_add:
                    print("######")
                    print("key =", key)
                    print(
                        "key should be one of ", self.remap_keys + self.remap_keys_add
                    )
                    print("return")
                    return

            if self._is_compressed():
                keys_input = self._compressed_keys(keys_input, keys == "all")
            self._allocate_remap_qq(ijk=[self.jx, self.kx], keys=keys_input)
            dtype = np.dtype(self.endian + "f4")

            target_nps = []
            for jr0 in range(1, self.jxr + 1):
                np0 = self.np_ijr[ir0 - 1, jr0 - 1]

                if jr0 == self.jr[np0]:
                    target_nps.append(np0)

            def _read_one(np0: int):
                if self._is_compressed():
                    out = self._read_remap_compressed(
                        n, np0, keys_input, sl=(i0 - self.iss[np0], slice(None), slice(None))
                    )
                    return (np0, self.jss[np0], self.jee[np0] + 1, out)

                n_ijk = self.iixl[np0] * self.jjxl[np0] * self.kx
                byte_n_ijk = n_ijk * 4  # for float32
                byte_n_ijk_mtype = byte_n_ijk * self.mtype

                offset = {
                    "pr": byte_n_ijk_mtype,
                    "te": byte_n_ijk_mtype + byte_n_ijk,
                    "op": byte_n_ijk_mtype + 2 * byte_n_ijk,
                }
                filepath = self._get_filepath_remap_qq(n, np0)
                out = {}
                with open(filepath, "rb") as f:
                    for key in keys_input:
                        if key in self.remap_keys:
                            m_idx = self.remap_keys.index(key)
                            f.seek(m_idx * byte_n_ijk, os.SEEK_SET)
                            buf = np.fromfile(f, dtype=dtype, count=n_ijk)
                            out[key] = buf.reshape(
                                (self.iixl[np0], self.jjxl[np0], self.kx), order="F"
                            )[i0 - self.iss[np0], :, :]
                        elif key in self.remap_keys_add:
                            f.seek(offset[key], os.SEEK_SET)
                            buf = np.fromfile(f, dtype=dtype, count=n_ijk)
                            out[key] = buf.reshape(
                                (self.iixl[np0], self.jjxl[np0], self.kx), order="F"
                            )[i0 - self.iss[np0], :, :]
                    j0, j1 = self.jss[np0], self.jee[np0] + 1
                    return (np0, j0, j1, out)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(_read_one, np0) for np0 in target_nps]
                for future in as_completed(futures):
                    np0, j0, j1, out = future.result()
                    for key, arr in out.items():
                        self.__dict__[key][j0:j1, :] = arr

            self.info = {}
            self.info["xs"] = self.x[i0]


class ZSelect(_BaseRemapReader):
    """
    Class for 2D selected data at a certain z

    Usage
    -----
    ``d.qz.read(zs, n)`` reads the plane at the grid nearest to ``z = zs`` at step ``n``.
    Then use ``d.qz.ro, d.qz.vx, ...`` (see Attributes).

    Note
    ----
    In R2D2plus runs, ``ro``, ``se``, ``pr`` and ``te`` are perturbations from the background
    ``d.p.ro0``, ``d.p.se0``, ``d.p.pr0``, ``d.p.te0`` (1D in x, margins excluded), as R2D2plus
    writes them; for the compressed format, pyR2D2 computes ``pr`` and ``te`` the same way.
    The total temperature is ``d.p.te0[:, None] + d.qz.te`` (x is the first axis).

    Important
    ---------
    pyR2D2.Data class can access this class as :code:`pyR2D2.Data.qz`

    """

    def read(self, zs: float, n: int):
        """
        Reads 2D selected data at a certain z (all variables).
        The data are stored as attributes: ``d.qz.ro``, ``d.qz.vx``, ...

        Parameters
        ----------
        zs : float
            A selected z for data; the nearest grid is read
        n : int
            A selected time step for data

        """
        k0 = np.argmin(np.abs(self.z - zs))

        if self._raw_missing(n, self.np_ijr.flatten()):
            self._read_zarr_region(n, 0, self.ix, 0, self.jx, k0, k0 + 1)
            for key in self.remap_keys + self.remap_keys_add:
                if self.__dict__.get(key) is not None and self.__dict__[key].ndim == 3:
                    self.__dict__[key] = self.__dict__[key][:, :, 0]
            self.info = {}
            self.info["zs"] = self.z[k0]
            return

        if self._is_compressed():
            keys = self._compressed_keys(self.remap_keys + self.remap_keys_add, True)
            self._allocate_remap_qq(ijk=[self.ix, self.jx], keys=keys)
            for ir0 in range(1, self.ixr + 1):
                for jr0 in range(1, self.jxr + 1):
                    np0 = self.np_ijr[ir0 - 1, jr0 - 1]
                    out = self._read_remap_compressed(
                        n, np0, keys, sl=(slice(None), slice(None), k0)
                    )
                    for key, arr in out.items():
                        self.__dict__[key][
                            self.iss[np0] : self.iee[np0] + 1,
                            self.jss[np0] : self.jee[np0] + 1,
                        ] = arr
            self.info = {}
            self.info["zs"] = self.z[k0]
            return

        self._allocate_remap_qq(ijk=[self.ix, self.jx])

        for ir0 in range(1, self.ixr + 1):
            for jr0 in range(1, self.jxr + 1):
                np0 = self.np_ijr[ir0 - 1, jr0 - 1]

                dtype = self._dtype_remap_qq(np0)
                filepath = self._get_filepath_remap_qq(n, np0)

                qqq_mem = np.memmap(filepath, dtype=dtype, mode="r", shape=(1,))
                qqq = qqq_mem[0]

                for key, m in zip(self.remap_keys, range(self.mtype)):
                    self.__dict__[key][
                        self.iss[np0] : self.iee[np0] + 1,
                        self.jss[np0] : self.jee[np0] + 1,
                    ] = qqq["qq"].reshape(
                        (self.iixl[np0], self.jjxl[np0], self.kx, self.mtype), order="F"
                    )[
                        :, :, k0, m
                    ]

                for key in self.remap_keys_add:
                    self.__dict__[key][
                        self.iss[np0] : self.iee[np0] + 1,
                        self.jss[np0] : self.jee[np0] + 1,
                    ] = qqq[key].reshape(
                        (self.iixl[np0], self.jjxl[np0], self.kx), order="F"
                    )[
                        :, :, k0
                    ]

        self.info = {}
        self.info["zs"] = self.z[k0]


class MPIRegion(_BaseRemapReader):
    """
    Class for 3D data at a selected MPI process

    Usage
    -----
    ``d.qm.read(ixrt, n)`` reads the ``ixrt``-th remap region (x direction) at step ``n``.
    Then use ``d.qm.ro, d.qm.vx, ...`` (see Attributes).

    Note
    ----
    In R2D2plus runs, ``ro``, ``se``, ``pr`` and ``te`` are perturbations from the background
    ``d.p.ro0``, ``d.p.se0``, ``d.p.pr0``, ``d.p.te0`` (1D in x, margins excluded), as R2D2plus
    writes them; for the compressed format, pyR2D2 computes ``pr`` and ``te`` the same way.
    The total temperature is ``d.p.te0[d.qm.i_ixrt, None, None] + d.qm.te`` (``d.qm.i_ixrt`` are the
    x indices of the region read; x is the first axis).

    Important
    ---------
    pyR2D2.Data class can access this class as :code:`pyR2D2.Data.qm`

    """

    def read(self, ixrt, n):
        """
        Reads 3D data of a selected MPI process in the x direction,
        corresponding to the ixrt-th region in the remap coordinate.
        The data are stored as attributes: ``d.qm.ro``, ``d.qm.vx``, ...;
        ``d.qm.i_ixrt`` are the x indices of the region.

        Parameters
        ----------
        ixrt : int
            A selected x-region (0<=ixrt<=ixr-1)
            Note
            ----
            ixr is the number of MPI process in x-direction

        n : int
            A selected time step for data
        """
        # corresponding MPI process
        nps = np.where(self.ir - 1 == ixrt)[0]
        # correnponding i range
        self.i_ixrt = np.where(self.i2ir - 1 == ixrt)[0]

        if self._raw_missing(n, [np0 for np0 in nps if self.iixl[np0] != 0]):
            self._read_zarr_region(
                n, self.i_ixrt[0], self.i_ixrt[-1] + 1, 0, self.jx, 0, self.kx
            )
            return

        if self._is_compressed():
            keys = self._compressed_keys(self.remap_keys + self.remap_keys_add, True)
            self._allocate_remap_qq(ijk=[len(self.i_ixrt), self.jx, self.kx], keys=keys)
            for np0 in nps:
                if self.iixl[np0] != 0:
                    out = self._read_remap_compressed(n, np0, keys)
                    for key, arr in out.items():
                        self.__dict__[key][:, self.jss[np0] : self.jee[np0] + 1, :] = arr
            return

        self._allocate_remap_qq(ijk=[len(self.i_ixrt), self.jx, self.kx])

        for np0 in nps:
            if self.iixl[np0] != 0:
                dtype = self._dtype_remap_qq(np0)
                filepath = self._get_filepath_remap_qq(n, np0)

                with open(filepath, "rb") as f:
                    qqq = np.fromfile(f, dtype=dtype, count=1)
                    for key, m in zip(self.remap_keys, range(self.mtype)):
                        self.__dict__[key][
                            :, self.jss[np0] : self.jee[np0] + 1, :
                        ] = qqq["qq"].reshape(
                            (self.iixl[np0], self.jjxl[np0], self.kx, self.mtype),
                            order="F",
                        )[
                            :, :, :, m
                        ]
                    for key in self.remap_keys_add:
                        self.__dict__[key][
                            :, self.jss[np0] : self.jee[np0] + 1, :
                        ] = qqq[key].reshape(
                            (self.iixl[np0], self.jjxl[np0], self.kx), order="F"
                        )[
                            :, :, :
                        ]


class FullData(_BaseRemapReader):
    """
    Class for 3D full data

    Usage
    -----
    ``d.qf.read(n)`` reads the whole 3D box at step ``n``.
    Then use ``d.qf.ro, d.qf.vx, ...`` (see Attributes).

    Note
    ----
    In R2D2plus runs, ``ro``, ``se``, ``pr`` and ``te`` are perturbations from the background
    ``d.p.ro0``, ``d.p.se0``, ``d.p.pr0``, ``d.p.te0`` (1D in x, margins excluded), as R2D2plus
    writes them; for the compressed format, pyR2D2 computes ``pr`` and ``te`` the same way.
    The total temperature is ``d.p.te0[:, None, None] + d.qf.te`` (x is the first axis).

    Important
    ---------
    pyR2D2.Data class can access this class as :code:`pyR2D2.Data.qf`


    """

    zarr_keys = ["ro", "vx", "vy", "vz", "bx", "by", "bz", "se"]

    def read(
        self,
        n: int,
        keys="all",
        max_workers: int = 1,
        zarr_flag: bool = False,
        verbose: bool = False,
    ):
        """
        Reads 3D full data
        The data are stored as attributes: ``d.qf.ro``, ``d.qf.vx``, ...

        Parameters
        ----------
        n : int
            A selected time step for data
        keys : str
            Kind of variable. Options are:
                - "all": all variables shown below are read
                - "ro" : density
                - "vx", "vy", "vz": velocities
                - "bx", "by", "bz": magnetic fields
                - "se": entropy
                - "pr": pressure (not included in zarr file)
                - "ph": div B cleaning (not included in zarr file)
                - "te": temperature (not included in zarr file)
                - "op": Opacity (not included in zarr file)

        max_workers : int
            Number of workers for parallel reading of binary files

        zarr_flag : bool
            If True, read from zarr format instead of binary format

        verbose : bool
            If True, print verbose output

        Notes
        -----
        If keys is 'all', all variables are read
        """

        # check if original binary files exists
        missing = False
        for ir0 in range(1, self.ixr + 1):
            for jr0 in range(1, self.jxr + 1):
                np0 = self.np_ijr[ir0 - 1, jr0 - 1]
                if ir0 == self.ir[np0] and jr0 == self.jr[np0]:

                    filepath = self._get_filepath_remap_qq(n, np0)
                    if not filepath.exists():
                        missing = True
                        break
            if missing:
                break

        if missing and not zarr_flag:
            if verbose:
                print("Some original binary files are missing.")
                print("Trying to read from zarr file.")
            zarr_flag = True

        if zarr_flag:
            qq, params = self._load_remap_zarr(n, keys, with_attrs=True)

            for key in qq.keys():
                self.__dict__[key] = qq[key]
            self.params = params

        else:

            if isinstance(keys, str):
                if keys == "all":
                    keys_input = self.remap_keys + self.remap_keys_add
                else:
                    keys_input = [keys]
            elif isinstance(keys, (list, tuple)):
                keys_input = list(keys)
            else:
                raise TypeError("keys must be str, list, or tuple")

            for key in keys_input:
                if key not in self.remap_keys + self.remap_keys_add:
                    print("######")
                    print("key =", key)
                    print(
                        "key should be one of ", self.remap_keys + self.remap_keys_add
                    )
                    print("return")
                    return

            if self._is_compressed():
                keys_input = self._compressed_keys(keys_input, keys == "all")
            self._allocate_remap_qq(ijk=[self.ix, self.jx, self.kx], keys=keys_input)
            dtype = np.dtype(self.endian + "f4")

            target_nps = []
            for ir0 in range(1, self.ixr + 1):
                for jr0 in range(1, self.jxr + 1):
                    np0 = self.np_ijr[ir0 - 1, jr0 - 1]
                    if ir0 == self.ir[np0] and jr0 == self.jr[np0]:
                        target_nps.append(np0)

            def _read_one(np0: int):
                if self._is_compressed():
                    out = self._read_remap_compressed(n, np0, keys_input)
                    i0, i1 = self.iss[np0], self.iee[np0] + 1
                    j0, j1 = self.jss[np0], self.jee[np0] + 1
                    return (np0, i0, i1, j0, j1, out)

                n_ijk = self.iixl[np0] * self.jjxl[np0] * self.kx
                byte_n_ijk = n_ijk * 4  # for float32
                byte_n_ijk_mtype = byte_n_ijk * self.mtype

                offset = {
                    "pr": byte_n_ijk_mtype,
                    "te": byte_n_ijk_mtype + byte_n_ijk,
                    "op": byte_n_ijk_mtype + 2 * byte_n_ijk,
                }
                filepath = self._get_filepath_remap_qq(n, np0)
                out = {}
                with open(filepath, "rb") as f:
                    for key in keys_input:
                        if key in self.remap_keys:
                            m_idx = self.remap_keys.index(key)
                            f.seek(m_idx * byte_n_ijk, os.SEEK_SET)
                            buf = np.fromfile(f, dtype=dtype, count=n_ijk)
                            out[key] = buf.reshape(
                                (self.iixl[np0], self.jjxl[np0], self.kx), order="F"
                            )
                        elif key in self.remap_keys_add:
                            f.seek(offset[key], os.SEEK_SET)
                            buf = np.fromfile(f, dtype=dtype, count=n_ijk)
                            out[key] = buf.reshape(
                                (self.iixl[np0], self.jjxl[np0], self.kx), order="F"
                            )
                i0, i1 = self.iss[np0], self.iee[np0] + 1
                j0, j1 = self.jss[np0], self.jee[np0] + 1
                return (np0, i0, i1, j0, j1, out)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(_read_one, np0) for np0 in target_nps]
                for future in as_completed(futures):
                    np0, i0, i1, j0, j1, out = future.result()
                    for key, arr in out.items():
                        self.__dict__[key][i0:i1, j0:j1, :] = arr

    def compress(
        self,
        n: int,
        zarr_filepath: str = None,
        i_start: int = None,
        i_size: int = None,
        j_start: int = None,
        j_size: int = None,
        k_start: int = None,
        k_size: int = None,
        chunks3d: tuple = None,
        keys: list | None = None,
        overwrite: bool = False,
        max_workers: int = 1,
        lightweight: bool = False,
    ):
        """
        Compresses the remap/qq/ data for a given time step n into zarr format

        Parameters
        ----------
        n : int
            A selected time step for data
        zarr_filepath : str, optional
            File path for the output zarr file. If None, the default file path is used. By default None.
        i_start : int, optional
            Starting index in i direction for the data to be compressed. If None, it starts from 0. By default None.
        i_size : int, optional
            Size in i direction for the data to be compressed. If None, it uses the full size in i direction. By default None.
        j_start : int, optional
            Starting index in j direction for the data to be compressed. If None, it starts from 0. By default None.
        j_size : int, optional
            Size in j direction for the data to be compressed. If None, it uses the full size in j direction. By default None.
        k_start : int, optional
            Starting index in k direction for the data to be compressed. If None, it starts from 0. By default None.
        k_size : int, optional
            Size in k direction for the data to be compressed. If None, it uses the full size in k direction. By default None.
        chunks3d : tuple, optional
            Chunk size for the 3D data in zarr format. If None, the chunk size is automatically determined. By default None.
        keys : list, optional
            List of variables to be compressed. By default, it includes all variables in zarr_keys.
        overwrite : bool, optional
            If True, overwrite the existing zarr file. If False and the zarr file already exists, the function will print a message and return without doing anything. By default False.
        max_workers : int, optional
            Number of workers for parallel reading of binary files when lightweight is True. By default 1.
        lightweight : bool, optional
            If True, the function reads and writes each variable separately to save memory. This is useful when the data is too large to fit in memory. By default False (all variables are read and written together).

        """
        if keys is None:
            keys = self.zarr_keys

        if zarr_filepath is None:
            zarr_filepath = self._get_filepath_remap_zarr(n)
        else:
            zarr_filepath = Path(zarr_filepath)

        if not overwrite and zarr_filepath.exists():
            print(
                f"File {zarr_filepath} already exists. Set overwrite=True to overwrite it."
            )
            return

        i_start = 0 if i_start is None else i_start
        i_size = self.ix if i_size is None else i_size
        j_start = 0 if j_start is None else j_start
        j_size = self.jx if j_size is None else j_size
        k_start = 0 if k_start is None else k_start
        k_size = self.kx if k_size is None else k_size

        if chunks3d is None:
            chunks3d = self.default_chunks3d(i_size, j_size, k_size)

        params_dict = {
            "i_start": i_start,
            "i_size": i_size,
            "j_start": j_start,
            "j_size": j_size,
            "k_start": k_start,
            "k_size": k_size,
        }

        vars_dict = {}
        vars_dict["x"] = self.x[i_start : i_start + i_size]
        vars_dict["y"] = self.y[j_start : j_start + j_size]
        vars_dict["z"] = self.z[k_start : k_start + k_size]
        pyR2D2.zarr_util.save(
            zarr_filepath, vars_dict, params_dict, chunks3d=chunks3d, mode="w"
        )

        if lightweight:
            for key in keys:
                print(key)
                self.read(n=n, keys=key, max_workers=max_workers, zarr_flag=False)
                arr = self.__dict__[key][
                    i_start : i_start + i_size,
                    j_start : j_start + j_size,
                    k_start : k_start + k_size,
                ]
                pyR2D2.zarr_util.save(
                    zarr_filepath, {key: arr}, chunks3d=chunks3d, mode="a"
                )
                del self.__dict__[key]
                del arr
                gc.collect()
        else:

            self.read(n=n, keys=keys, max_workers=max_workers, zarr_flag=False)

            vars_dict = {}
            for key in keys:
                vars_dict[key] = self.__dict__[key][
                    i_start : i_start + i_size,
                    j_start : j_start + j_size,
                    k_start : k_start + k_size,
                ]
            pyR2D2.zarr_util.save(
                zarr_filepath, vars_dict, params_dict, chunks3d=chunks3d, mode="a"
            )

    @staticmethod
    def default_chunks3d(i_size, j_size, k_size):
        """3D の zarr の既定のチャンク (64 MB 以下、i を先に半分にする)。"""
        i_size_chunk = i_size
        j_size_chunk = j_size
        k_size_chunk = k_size

        target_size = 2**24  # 64 MB for float32

        i_count = 1
        jk_count = 1
        jk_priority = 3  # priority for j and k to be halved compared to i
        while i_size_chunk * j_size_chunk * k_size_chunk > target_size:
            if i_count <= jk_count * jk_priority:
                i_size_chunk = max(i_size_chunk // 2, 1)
                i_count += 1
            else:
                j_size_chunk = max(j_size_chunk // 2, 1)
                k_size_chunk = max(k_size_chunk // 2, 1)
                jk_count += 1

        return (i_size_chunk, j_size_chunk, k_size_chunk)

    @staticmethod
    def _check_core(qq1, qq2, key):
        if (abs(qq1 - qq2).sum() / (abs(qq1).sum() + 1e-12)) > 1e-6:
            print(f"Data mismatch for {key}.")
            return False
        return True

    def check(
        self,
        n: int,
        keys: list | None = None,
        max_workers: int = 1,
        lightweight: bool = False,
    ):
        """
        Check if the remap/qq/ file exists for all MPI processes for a given time step n

        Parameters
        ----------
        n : int
            A selected time step for data
        keys : list or str
            List of values to check. If the check fails for any of the values, the function returns False. By default, all values are checked.
        lightweight : bool
            If True, check is done for each value separately to save memory. This is useful when the data is too large to fit in memory. By default, False (all values are checked together).
        """
        if keys is None:
            keys = self.zarr_keys

        zarr_filepath = self._get_filepath_remap_zarr(n)
        if not zarr_filepath.exists():
            print(
                f"Zarr file does not exist at n={n}. Please run FullData.compress() to create it."
            )
            return False

        for key in keys:
            if not key in pyR2D2.zarr_util.list_vars(zarr_filepath):
                print(
                    f"Variable {key} does not exist in zarr file at n={n}. Please run FullData.compress() to create it."
                )
                return False

        for np0 in range(self.npe):
            filepath = self._get_filepath_remap_qq(n, np0)
            if self.iixl[np0] * self.jjxl[np0] != 0:
                if not filepath.exists():
                    print(f"File {filepath} does not exist. Anyway you can delete it.")
                    return True

        if lightweight:
            for i in range(0, self.ix, self.ix // 3):
                self.qx.read(self.x[i], n=n, zarr_flag=True)
                qq_copy = {}
                for key in keys:
                    if key in self.remap_keys + self.remap_keys_add:
                        qq_copy[key] = self.qx.__dict__[key].copy()
                self.qx.read(self.x[i], n=n, zarr_flag=False)
                for key in keys:
                    if key in self.remap_keys + self.remap_keys_add:
                        if not self._check_core(
                            qq_copy[key], self.qx.__dict__[key], key
                        ):
                            return False
        else:
            self.read(n=n, keys=keys, zarr_flag=True, max_workers=max_workers)
            qq_copy = {}
            for key in keys:
                if key in self.remap_keys + self.remap_keys_add:
                    qq_copy[key] = self.__dict__[key].copy()

            self.read(n=n, keys=keys, zarr_flag=False)
            for key in keys:
                if not self._check_core(qq_copy[key], self.__dict__[key], key):
                    return False

        print(f"Check passed at n={n}")
        return True

    def delete(self, n: int, force: bool = False, lightweight: bool = False):
        """
        Delete the remap/qq/ file for a given time step n

        Parameters
        ----------
        n : int
            A selected time step for data
        force : bool
            If True, delete the files even if the check fails
        lightweight : bool
            If True, delete the zarr file for each value separately to save memory. This is useful when the data is too large to fit in memory. By default, False (all values are deleted together).
        """

        if force:
            check_flag = True
        else:
            check_flag = self.check(n=n, lightweight=lightweight)

        if check_flag:
            if (self.datadir / "remap" / "qq" / "00000").is_dir():
                base = self.datadir / "remap" / "qq"
                print(
                    "Deleting files in",
                    f"{base}/*/*/qq.dac.{n:08d}.*",
                )
                for np0 in range(self.npe):

                    filepath = self._get_filepath_remap_qq(n, np0)
                    if filepath.exists():
                        filepath.unlink()
            else:
                print(
                    "Deleting",
                    f"{self.datadir / 'remap' / 'qq'}/qq.dac.{n:08d}.*",
                )
                pattern = f"qq.dac.{n:08d}.*"
                subprocess.run(
                    [
                        "find",
                        str(self.datadir / "remap" / "qq"),
                        "-maxdepth",
                        "1",
                        "-name",
                        pattern,
                        "-delete",
                    ],
                    check=True,
                )

    def clear(self, keys="all"):
        """
        Free the memory used for remap/qq/ data
        """

        if isinstance(keys, str):
            if keys == "all":
                keys = self.remap_keys + self.remap_keys_add
            else:
                keys = [keys]

        for key in keys:
            if hasattr(self, key):
                self.__dict__[key] = None

        gc.collect()

    def zip(self, n: int, overwrite: bool = False, remove_original: bool = False):
        """
        Compress the remap/qq/ data for a given time step n into a zip file

        Parameters
        ----------
        n : int
            A selected time step for data.
        overwrite : bool
            If True, overwrite an existing zip file.
        remove_original : bool
            If True, remove the original .zarr directory after verifying that the zip file is equivalent.
        """

        zarr_filepath = self._get_filepath_remap_zarr(n)
        return pyR2D2.zarr_util.zip_zarr(
            zarr_filepath, overwrite=overwrite, remove_original=remove_original
        )


class RestrictedData(_BaseRemapReader):
    """
    Class for 3D restricted-volume data

    Usage
    -----
    ``d.qr.read(n, keys, x0=..., x1=..., y0=..., y1=..., z0=..., z1=...)`` reads only the
    sub-volume at step ``n``. Then use ``d.qr.ro, ...`` (see Attributes).
    The coordinates of the sub-volume are ``d.qr.info["x"]``, ``d.qr.info["y"]`` and ``d.qr.info["z"]``;
    ``d.qr.x`` and so on are those of the whole domain.

    Note
    ----
    In R2D2plus runs, ``ro``, ``se``, ``pr`` and ``te`` are perturbations from the background
    ``d.p.ro0``, ``d.p.se0``, ``d.p.pr0``, ``d.p.te0`` (1D in x, margins excluded), as R2D2plus
    writes them; for the compressed format, pyR2D2 computes ``pr`` and ``te`` the same way.
    The total temperature is ``d.p.te0[i0:i1 + 1, None, None] + d.qr.te``, where
    ``i0 = np.argmin(np.abs(d.p.x - x0))`` and ``i1 = np.argmin(np.abs(d.p.x - x1))`` (x is the first axis).

    Important
    ---------
    pyR2D2.Data class can access this class as :code:`pyR2D2.Data.qr`

    """

    def read(
        self,
        n: int,
        keys: list,
        x0: float = None,
        x1: float = None,
        y0: float = None,
        y1: float = None,
        z0: float = None,
        z1: float = None,
        zarr_flag: bool = False,
        verbose: bool = False,
    ):
        """
        Reads 3D restricted-area data
        The data are stored as attributes: ``d.qr.ro``, ``d.qr.vx``, ...

        Parameters
        ----------
        n : int
            A selected time step for data
        keys : list of str
            See :meth:`pyR2D2.FullData.read` for options

        x0, y0, z0 : float
            Minimum x, y, z by default, the minimum of the domain
        x1, y1, z1 : float
            Maximum x, y, z by default, the maximum of the domain
        zarr_flag : bool
            If True, read from zarr format instead of binary format
        verbose : bool
            If True, print verbose output
        """

        if x0 is None:
            x0 = self.x[0]
        if x1 is None:
            x1 = self.x[-1]
        if y0 is None:
            y0 = self.y[0]
        if y1 is None:
            y1 = self.y[-1]
        if z0 is None:
            z0 = self.z[0]
        if z1 is None:
            z1 = self.z[-1]

        i0, i1 = np.argmin(abs(self.x - x0)), np.argmin(abs(self.x - x1))
        j0, j1 = np.argmin(abs(self.y - y0)), np.argmin(abs(self.y - y1))
        k0, k1 = np.argmin(abs(self.z - z0)), np.argmin(abs(self.z - z1))
        ixr = i1 - i0 + 1
        jxr = j1 - j0 + 1
        kxr = k1 - k0 + 1

        # check if original binary files exists
        missing = False
        for ir0 in range(1, self.ixr + 1):
            for jr0 in range(1, self.jxr + 1):
                np0 = self.np_ijr[ir0 - 1, jr0 - 1]
                if ir0 == self.ir[np0] and jr0 == self.jr[np0]:

                    filepath = self._get_filepath_remap_qq(n, np0)
                    if not filepath.exists():
                        missing = True
                        break
            if missing:
                break

        if missing and not zarr_flag:
            if verbose:
                print("Some original binary files are missing.")
                print("Trying to read from zarr file.")
            zarr_flag = True

        if zarr_flag:
            qq, params = self._load_remap_zarr(
                n, keys, i0=i0, i1=i1 + 1, j0=j0, j1=j1 + 1, k0=k0, k1=k1 + 1, with_attrs=True
            )

            for key in qq.keys():
                self.__dict__[key] = qq[key]

        else:
            if isinstance(keys, str):
                if keys == "all":
                    keys_input = self.remap_keys + self.remap_keys_add
                else:
                    keys_input = [keys]
            elif isinstance(keys, (list, tuple)):
                keys_input = list(keys)
            else:
                raise TypeError("keys must be str, list, or tuple")

            if self._is_compressed():
                keys_input = self._compressed_keys(keys_input, keys == "all")

            for key in keys_input:
                self.__dict__[key] = np.zeros((ixr, jxr, kxr), dtype=np.float32)

            for ir0 in range(1, self.ixr + 1):
                for jr0 in range(1, self.jxr + 1):
                    np0 = self.np_ijr[ir0 - 1, jr0 - 1]

                    if not (
                        self.iss[np0] > i1
                        or self.iee[np0] < i0
                        or self.jss[np0] > j1
                        or self.jee[np0] < j0
                    ):

                        if self._is_compressed():
                            isrt_rcv = max([0, self.iss[np0] - i0])
                            iend_rcv = min([ixr, self.iee[np0] - i0 + 1])
                            jsrt_rcv = max([0, self.jss[np0] - j0])
                            jend_rcv = min([jxr, self.jee[np0] - j0 + 1])
                            isrt_snd = isrt_rcv - (self.iss[np0] - i0)
                            iend_snd = isrt_snd + (iend_rcv - isrt_rcv)
                            jsrt_snd = jsrt_rcv - (self.jss[np0] - j0)
                            jend_snd = jsrt_snd + (jend_rcv - jsrt_rcv)
                            out = self._read_remap_compressed(
                                n,
                                np0,
                                keys_input,
                                sl=(
                                    slice(isrt_snd, iend_snd),
                                    slice(jsrt_snd, jend_snd),
                                    slice(k0, k1 + 1),
                                ),
                            )
                            for key, arr in out.items():
                                self.__dict__[key][
                                    isrt_rcv:iend_rcv, jsrt_rcv:jend_rcv, :
                                ] = arr
                            continue

                        dtype = self._dtype_remap_qq(np0)
                        filepath = self._get_filepath_remap_qq(n, np0)

                        with open(filepath, "rb") as f:
                            qqq = np.fromfile(f, dtype=dtype, count=1)

                            for key in keys_input:
                                isrt_rcv = max([0, self.iss[np0] - i0])
                                iend_rcv = min([ixr, self.iee[np0] - i0 + 1])
                                jsrt_rcv = max([0, self.jss[np0] - j0])
                                jend_rcv = min([jxr, self.jee[np0] - j0 + 1])

                                isrt_snd = isrt_rcv - (self.iss[np0] - i0)
                                iend_snd = isrt_snd + (iend_rcv - isrt_rcv)
                                jsrt_snd = jsrt_rcv - (self.jss[np0] - j0)
                                jend_snd = jsrt_snd + (jend_rcv - jsrt_rcv)

                                if key in self.remap_keys:
                                    m = self.remap_keys.index(key)

                                    self.__dict__[key][
                                        isrt_rcv:iend_rcv, jsrt_rcv:jend_rcv, :
                                    ] = qqq["qq"].reshape(
                                        (
                                            self.iixl[np0],
                                            self.jjxl[np0],
                                            self.kx,
                                            self.mtype,
                                        ),
                                        order="F",
                                    )[
                                        isrt_snd:iend_snd,
                                        jsrt_snd:jend_snd,
                                        k0 : k1 + 1,
                                        m,
                                    ]
                                else:
                                    self.__dict__[key][
                                        isrt_rcv:iend_rcv, jsrt_rcv:jend_rcv, :
                                    ] = qqq[key].reshape(
                                        (self.iixl[np0], self.jjxl[np0], self.kx),
                                        order="F",
                                    )[
                                        isrt_snd:iend_snd,
                                        jsrt_snd:jend_snd,
                                        k0 : k1 + 1,
                                    ]

        self.info = {
            "x": self.x[i0 : i1 + 1],
            "y": self.y[j0 : j1 + 1],
            "z": self.z[k0 : k1 + 1],
        }


for _cls in (XSelect, ZSelect, MPIRegion, FullData, RestrictedData):
    # cleandoc: Python 3.13 からは __doc__ の字下げが取れている。どの版でも同じ形にそろえる
    _cls.__doc__ = inspect.cleandoc(_cls.__doc__) + "\n" + textwrap.dedent(_REMAP_ATTRIBUTES)
del _cls


class OpticalDepth(_BaseReader):
    """
    Class for 2D data at certain optical depths

    Usage
    -----
    ``d.qt.read(n)`` reads the tau = 1, 0.1, 0.01 surfaces at step ``n`` (the number ``nd_tau``).
    Then use ``d.qt.ro, d.qt.te, d.qt.vx, d.qt.he, d.qt.fr, ...`` for tau = 1,
    ``d.qt.ro01, d.qt.te01, ...`` for tau = 0.1 and ``d.qt.ro001, d.qt.te001, ...`` for tau = 0.01
    (see Attributes). The emergent intensity is ``d.qt.rt`` only (see ``rt`` below).
    The time of the step is ``d.time_read(n, tau=True)``.

    Important
    ---------
    pyR2D2.Data class can access this class as :code:`pyR2D2.Data.qt`

    Note
    ----
    ``ro``, ``se``, ``pr`` and ``te`` on the tau surfaces are **total** values, not perturbations
    from the background (unlike ``d.qf``, ``d.qs`` and the other readers of the 3D box).
    tau is the gray (Rosseland) optical depth, integrated vertically from the top of the box.
    R2D2plus writes the tau surfaces only in 3D photospheric runs with the multi-ray radiative
    transfer; 2D runs have ``d.q2.tu`` and ``d.q2.fr`` instead.

    Each attribute below except ``rt`` has three arrays of the shape ``(jx, kx)``, at the optical
    depths 1, 0.1 and 0.01: for example ``te``, ``te01`` and ``te001``, or ``height``,
    ``height01`` and ``height001``.

    **Missing points.**
    Where a tau surface is not inside the box (it lies above the top or below the bottom),
    R2D2plus writes zero for all quantities of that tau. Find these points with the density: ``d.qt.ro001 == 0`` (and so
    on) marks them. There ``ro``, ``se``, ``pr``, ``te``, ``vx`` ... ``bz``, ``fr`` and ``height``
    are zero. Two attributes are not zero:

    - ``he``, ``he01``, ``he001`` are ``rstar`` there in the compressed format, because pyR2D2
      adds ``rstar`` to the written ``height`` (zero). It is not a surface at the height 0; mask
      with ``ro* > 0``. (In the legacy format the file has the radius itself, and ``he*`` is zero.)
    - ``rt`` has its normal value, as it does not belong to a tau surface.

    R2D2plus の多群輻射輸送 (m_in > 13 のファイル) では、群別の射出強度が
    rt1, rt2, ... という属性で読める (rt と同じく箱の上端の値で、面ごとの値ではない。
    rt1_01 などは 0)。rt は群の和。

    R2D2plus の新出力形式 (``format = "compressed"``) では、pr, te は tau 面の
    ro, se (全量) から計算した値、he は ``rstar + height`` (倍精度の半径)。書かれた
    ``r - rstar`` [cm] は height, height01, height001 で読める。

    Attributes
    ----------
    rt : numpy.ndarray, float32
        emergent radiative intensity [erg cm^-2 s^-1 sr^-1]: the frequency-integrated (gray)
        intensity of the vertically upward ray (mu = 1), integrated from the bottom to the top of
        the box, at the top of the box. It is one value per column, not a value on a tau surface:
        only ``rt`` has it, and ``rt01`` and ``rt001`` are zero everywhere.
        In a run with the corona, it includes the gray emission of the corona, so it is not the
        brightness of the photosphere; use ``fr`` then.
    ro : numpy.ndarray, float32
        density [g cm^-3] (total)
    se : numpy.ndarray, float32
        specific entropy [erg g^-1 K^-1] (total)
    pr : numpy.ndarray, float32
        pressure [dyn cm^-2] (total; not included in zarr file)
    te : numpy.ndarray, float32
        temperature [K] (total; not included in zarr file)
    vx : numpy.ndarray, float32
        x velocity [cm s^-1]. x is the vertical (radial) direction.
    vy : numpy.ndarray, float32
        y velocity [cm s^-1]
    vz : numpy.ndarray, float32
        z velocity [cm s^-1]
    bx : numpy.ndarray, float32
        x (vertical) magnetic field [G]
    by : numpy.ndarray, float32
        y magnetic field [G]
    bz : numpy.ndarray, float32
        z magnetic field [G]
    he : numpy.ndarray
        radius of the tau surface from the center of the star [cm], i.e. ``rstar + height``
        (not the height above the photosphere). float64 in the compressed format, float32 in
        the legacy format.
    height : numpy.ndarray, float32
        height of the tau surface from ``d.p.rstar``, ``r - rstar`` [cm]
        (compressed format only)
    fr : numpy.ndarray, float32
        vertical radiative flux at the tau surface [erg cm^-2 s^-1], positive upward (net flux)

    """

    zarr_keys = [
        "rt",
        "ro",
        "ro01",
        "ro001",
        "se",
        "se01",
        "se001",
        "vx",
        "vx01",
        "vx001",
        "vy",
        "vy01",
        "vy001",
        "vz",
        "vz01",
        "vz001",
        "bx",
        "bx01",
        "bx001",
        "by",
        "by01",
        "by001",
        "bz",
        "bz01",
        "bz001",
        "he",
        "he01",
        "he001",
        "fr",
        "fr01",
        "fr001",
    ]

    def __init__(self, data):
        self.data = data
        self.value_keys = [
            "rt",
            "ro",
            "se",
            "pr",
            "te",
            "vx",
            "vy",
            "vz",
            "bx",
            "by",
            "bz",
            "he",
            "fr",
        ]

        for key in self.value_keys:
            for tau in ["", "01", "001"]:
                self.__dict__[key + tau] = None

    def _get_filepath_optical_depth(self, n: int):
        if self._is_compressed():
            return _compressed.format_path(self.datadir, self.format_info, "tau", nd_tau=n)
        return self.datadir / "tau" / f"qq.dac.{n:08d}"

    def _read_compressed(self, n: int):
        """
        新出力形式 (R2D2plus DEC-576) の tau を読み、従来と同じ属性にする。

        並びは ``format.toml`` の ``tau_quantities`` (既定は ``in, ro, se, vx, vy,
        vz, bx, by, bz, height, fr``) + 多群の群別強度。従来との違いと対応:

        * ``in`` → ``rt`` (射出強度)
        * ``pr``, ``te`` は書かれないので、tau 面の ``ro``, ``se`` (全量) から
          R2D2plus と同じ式 (単精度の総量を倍精度へ広げて表を引き、単精度へ丸める)
          で計算する。
        * ``height`` は ``r - rstar`` [cm] (単精度)。そのまま ``height``,
          ``height01``, ``height001`` として読める。従来の ``he`` (中心からの半径)
          は ``rstar + height`` を**倍精度**で返す。従来の単精度の半径は
          約 82 m 刻みだったが、こちらはその丸めを含まない
          (従来値との差は単精度の半径の丸め幅 4096 cm 以下)。
        """
        info = self.format_info
        quantities = list(info["tau_quantities"])
        # params.dac の m_in は従来の値 (13 [+ 群の数]) のまま書かれる
        n_groups = self.m_in - len(self.value_keys)
        m_in = len(quantities) + n_groups
        with open(self._get_filepath_optical_depth(n), "rb") as f:
            qq = np.fromfile(f, self.endian + "f", self.m_tu * m_in * self.jx * self.kx)
        qq = qq.reshape((self.m_tu, m_in, self.jx, self.kx), order="F")

        rename = {"in": "rt"}
        taus = ["", "01", "001"]
        for mk, name in enumerate(quantities):
            key = rename.get(name, name)
            for mt, tau in enumerate(taus):
                self.__dict__[key + tau] = qq[mt, mk, :, :]
        for g in range(n_groups):
            for mt, tau in enumerate(taus):
                self.__dict__[f"rt{g + 1}" + tau] = qq[mt, len(quantities) + g, :, :]

        if "height" in quantities:
            if info.get("tau_height_origin", "rstar") == "rstar":
                origin = float(info.get("rstar", self.rstar))
            else:
                origin = 0.0
            for tau in taus:
                self.__dict__["he" + tau] = origin + self.__dict__["height" + tau].astype(
                    np.float64
                )

        if "ro" in quantities and "se" in quantities:
            eos = None
            for tau in taus:
                for key in ["pr", "te"]:
                    if key in quantities:
                        continue
                    if eos is None:
                        eos = _compressed.compressed_eos(self.data.p)
                    self.__dict__[key + tau] = eos.total(
                        key, self.__dict__["ro" + tau], self.__dict__["se" + tau]
                    )

    def _get_filepath_optical_depth_zarr(self, n: int):
        return self.datadir / "tau" / "zarr" / f"qq.{n:08d}.zarr"

    def read(
        self,
        n: int,
        zarr_flag: bool = False,
        verbose: bool = False,
        keys: str | list | tuple = "all",
        j0: int = None,
        j1: int = None,
        k0: int = None,
        k1: int = None,
    ):
        """
        Reads 2D data at certain optical depths.
        The data are stored as attributes: ``d.qt.ro``, ``d.qt.ro01``, ``d.qt.ro001``, ...
        In this version the selected optical depth is 1, 0.1, and 0.01

        Parameters
        ----------
        n : int
            A selected time step for data
        zarr_flag : bool, optional
            Whether to read from zarr file, by default False
        verbose : bool, optional
            Whether to print verbose output, by default False
        keys : str or list or tuple, optional
            List of values to read. If 'all', all values are read. By default 'all'.
            It works only when the data come from zarr (``zarr_flag=True``, or no binary file for ``n``).
            The binary file (``qq.dac.*`` or, in the compressed format, ``qq.c.*``) is always read
            whole. With zarr, attributes not in ``keys`` keep the
            values of the previous read. ``pr`` and ``te`` of a run in the compressed format are not
            in the zarr; they are made from ``ro`` and ``se`` (read for this).
            ``d.qt.read(n, ["te"])`` is the same as ``d.qt.read(n, keys=["te"])``, as in
            ``d.qf.read(n, keys)`` (before 2026-11-11 the list went to ``zarr_flag``).
        j0 : int, optional
            Starting index for the j dimension, by default None
        j1 : int, optional
            Ending index + 1 for the j dimension, by default None
        k0 : int, optional
            Starting index for the k dimension, by default None
        k1 : int, optional
            Ending index + 1 for the k dimension, by default None
        """

        # d.qf.read(n, keys) と同じく 2 番目に keys を書いた呼び方 (以前は zarr_flag に入り、
        # keys は "all" のまま zarr を読んでいた)
        if isinstance(zarr_flag, (str, list, tuple)):
            if keys != "all":
                raise TypeError("keys given twice: as the second argument and as keys=")
            keys, zarr_flag = zarr_flag, False

        if j0 is None:
            j0 = 0
        if j1 is None:
            j1 = self.jx
        if k0 is None:
            k0 = 0
        if k1 is None:
            k1 = self.kx

        if not zarr_flag:
            if not self._get_filepath_optical_depth(n).exists():
                if verbose:
                    print(
                        f"File {self._get_filepath_optical_depth(n)} does not exist. Trying to read from zarr file."
                    )
                zarr_flag = True

        if zarr_flag:
            if isinstance(keys, str):
                if keys == "all":
                    names = "all"
                else:
                    names = [keys]
            elif isinstance(keys, (list, tuple)):
                names = list(keys)
            else:
                raise TypeError("keys must be str, list, or tuple")

            zarr_filepath = self._get_filepath_optical_depth_zarr(n)
            if not _zarr_zarrzip_exists(zarr_filepath):
                raise FileNotFoundError(f"no tau output at n={n} (neither the binary file nor {zarr_filepath} exists)")

            want = None
            if names != "all":
                # 新出力形式の zarr に無い pr, te (と he) は ro, se (height) から作る
                have = set(pyR2D2.zarr_util.list_vars(zarr_filepath))
                want = names
                load_names = []
                for key in names:
                    base, tau = key.rstrip("01"), key[len(key.rstrip("01")):]
                    if key in have:
                        load_names.append(key)
                    elif self._is_compressed() and base in ("pr", "te"):
                        load_names += ["ro" + tau, "se" + tau]
                    elif self._is_compressed() and base == "he" and "height" + tau in have:
                        load_names.append("height" + tau)
                    else:
                        raise KeyError(f"{key!r} is not in {zarr_filepath} (it has {sorted(have)})")
                names = list(dict.fromkeys(load_names))

            qq = pyR2D2.zarr_util.load(
                zarr_filepath, names=names, i0=j0, i1=j1, j0=k0, j1=k1
            )

            for key in qq.keys():
                self.__dict__[key] = qq[key]

            # 新出力形式の tau を r2d2plus-pack でまとめたものは height を持つ。he は
            # _read_compressed と同じく rstar + height を倍精度で作る
            if self._is_compressed():
                origin = 0.0
                if self.format_info.get("tau_height_origin", "rstar") == "rstar":
                    origin = float(self.format_info.get("rstar", self.rstar))
                eos = None
                for tau in ["", "01", "001"]:
                    if "height" + tau in qq and "he" + tau not in qq:
                        self.__dict__["he" + tau] = origin + qq["height" + tau].astype(
                            np.float64
                        )
                    if "ro" + tau not in qq or "se" + tau not in qq:
                        continue
                    for key in ["pr", "te"]:
                        if key + tau in qq:
                            continue
                        if eos is None:
                            eos = _compressed.compressed_eos(self.data.p)
                        self.__dict__[key + tau] = eos.total(
                            key, qq["ro" + tau], qq["se" + tau]
                        )

            self.info = {
                "y": self.y[j0:j1],
                "z": self.z[k0:k1],
            }

            return

        elif self._is_compressed():
            self._read_compressed(n)

        else:

            with open(self.datadir / "tau" / f"qq.dac.{n:08d}", "rb") as f:
                qq = np.fromfile(
                    f, self.endian + "f", self.m_tu * self.m_in * self.jx * self.kx
                )

            for key, mk in zip(self.value_keys, range(len(self.value_keys))):
                for tau, mt in zip(["", "01", "001"], range(3)):
                    self.__dict__[key + tau] = qq.reshape(
                        (self.m_tu, self.m_in, self.jx, self.kx), order="F"
                    )[mt, mk, :, :]

            # R2D2plus の多群輻射輸送 (DEC-277) は群別の射出強度を 14 番目
            # 以降に追記する (m_in = 13 + ngroup)。従来のファイル (m_in = 13、
            # Fortran 版 R2D2 を含む) では n_groups = 0 になり、この節は
            # 何もしない (後方互換)。群別は rt1, rt2, ... という属性になり、
            # rt と同じく tau = 1 の面だけ意味を持つ (rt1_01 等は 0 のまま)。
            n_groups = self.m_in - len(self.value_keys)
            for g in range(n_groups):
                key = f"rt{g + 1}"
                for tau, mt in zip(["", "01", "001"], range(3)):
                    self.__dict__[key + tau] = qq.reshape(
                        (self.m_tu, self.m_in, self.jx, self.kx), order="F"
                    )[mt, len(self.value_keys) + g, :, :]

    def compress(
        self,
        n: int,
        zarr_filepath: str = None,
        keys: list | None = None,
        overwrite: bool = False,
    ):
        if keys is None:
            keys = self.zarr_keys

        if zarr_filepath is None:
            zarr_filepath = self._get_filepath_optical_depth_zarr(n)
        else:
            zarr_filepath = Path(zarr_filepath)

        if not overwrite and zarr_filepath.exists():
            print(
                f"File {zarr_filepath} already exists. Set overwrite=True to overwrite it."
            )
            return

        self.read(n=n, zarr_flag=False)
        chunk_max = 4096
        chunks3d = (1, min(self.jx, chunk_max), min(self.kx, chunk_max))
        vars_dict = {}
        for key in keys:
            vars_dict[key] = self.__dict__[key]

        params_dict = {}
        pyR2D2.zarr_util.save(
            zarr_filepath, vars_dict, params_dict, chunks3d=chunks3d, mode="w"
        )

    def check(self, n: int, keys: list | None = None):
        """
        Check if the tau/qq/ file exists for a given time step n

        Parameters
        ----------
        n : int
            A selected time step for data
        keys : list or str
            List of values to check. If the check fails for any of the values, the function returns False. By default, all values are checked.
        """
        if keys is None:
            keys = self.zarr_keys

        zarr_filepath = self._get_filepath_optical_depth_zarr(n)
        if not zarr_filepath.exists():
            print(
                f"Zarr file does not exist at n={n}. Please run OpticalDepth.compress() to create it."
            )
            return False

        for key in keys:
            if key not in pyR2D2.zarr_util.list_vars(zarr_filepath):
                print(
                    f"Variable {key} does not exist in zarr file at n={n}. Please run OpticalDepth.compress() to create it."
                )
                return False

        self.read(n=n, zarr_flag=True)
        qq_copy = {}
        for key in keys:
            qq_copy[key] = self.__dict__[key].copy()

        self.read(n=n, zarr_flag=False)
        for key in keys:
            if not np.allclose(qq_copy[key], self.__dict__[key], rtol=1e-6, atol=1e-12):
                print(f"Data mismatch for {key}.")
                return False

        print(f"Check passed at n={n}")
        return True

    def delete(self, n: int, force: bool = False):
        """
        Delete the tau/qq/ file for a given time step n

        Parameters
        ----------
        n : int
            A selected time step for data
        force : bool
            If True, delete the files even if the check fails
        """

        if force:
            check_flag = True
        else:
            check_flag = self.check(n=n)

        if check_flag:
            filepath = self._get_filepath_optical_depth(n)
            if filepath.exists():
                print(f"Deleting {filepath}.")
                filepath.unlink()

    def zip(self, n: int, overwrite: bool = False, remove_original: bool = False):
        """
        Compress the tau data for a given time step n into a zip file

        Parameters
        ----------
        n : int
            A selected time step for data.
        overwrite : bool
            If True, overwrite an existing zip file.
        remove_original : bool
            If True, remove the original .zarr directory after verifying that the zip file is equivalent.
        """

        zarr_filepath = self._get_filepath_optical_depth_zarr(n)
        return pyR2D2.zarr_util.zip_zarr(
            zarr_filepath, overwrite=overwrite, remove_original=remove_original
        )


class OnTheFly(_BaseReader):
    """
    Class for on-the-fly analysis data
    Mean, RMS, and correlation are done in longitudinal or z directions.

    Usage
    -----
    ``d.vc.read(n)`` reads all on-the-fly diagnostics at step ``n`` (the number ``nd_vl``).
    Then use e.g. ``d.vc.rom, d.vc.sem, d.vc.serms`` (means/RMS vs height) and
    ``d.vc.se_xz, d.vc.bx_xy`` (2D cuts). ``read`` also reads ``d.vc.etm``
    (R2D2plus only; :py:meth:`read_et` reads it alone). See Attributes for the full list:
    it has the names of this run (``d.p.cl``), in the order of the files ``vl_xy``, ``vl_xz``,
    ``vl_flux`` (and ``vl_spex`` in the Yin-Yang grid). Means ``<q>`` are arithmetic means over
    the second horizontal axis (z, or longitude), so the arrays are (x, y); x is vertical.
    Meanings and units follow the R2D2plus manual (output_quantities).

    R2D2plus の量の並び 2 (restart の ``vl_layout = 2``、DEC-671) のランは、
    ``vl_xy`` に B と電流の相関・項目別の加熱率 (``qrk`` など) が、``vl_flux`` に
    熱伝導の流束 ``fc`` が増える (名前は ``c.dac`` から読むので属性はそのまま出る)。
    さらに高さごとの度数分布 ``hist_te``, ``hist_ro`` (:py:meth:`read_hist`) と、
    視線ごとの emission measure ``em_x``, ``em_y``, ``em_z`` (:py:meth:`read_dem`) を
    ``read`` が一緒に読む。ファイルの無いランでは ``None``。
    EM から AIA・XRT の強度を作るのは :py:mod:`pyR2D2.synth.euv`。


    Important
    ---------
    pyR2D2.Data class can access this class as :code:`pyR2D2.Data.vc`

    """

    def __init__(self, data):
        self.data = data

        if self.nx * self.ny * self.nz == 8:

            m_total = self.m2d_xy + self.m2d_xz + self.m2d_flux
            if self.geometry == "YinYang":
                m_total += self.m2d_spex

            for m in range(m_total):
                self.__dict__[self.cl[m]] = None

        # ⟨ρe⟩ (R2D2plus が追加した C++ 独自の vl_et.dac)。cl には載らない
        # 追加変数なので個別に初期化する。Fortran のランでは None のまま。
        self.etm = None
        # 量の並び 2 の度数分布と EM (vl_hist.dac・vl_dem.dac)。これも cl には載らない
        self.hist_te = None
        self.hist_ro = None
        self.em_x = None
        self.em_y = None
        self.em_z = None

        self._generate_docstring()

    def read(self, n):
        """
        Reads on-the-fly analysis data (``remap/vl``).
        The data are stored as attributes: ``d.vc.rom``, ``d.vc.se_xz``, ... (names in ``d.p.cl``).
        ``etm``, ``hist_te``, ``hist_ro``, ``em_x``, ``em_y`` and ``em_z`` are read as well
        (``None`` when the run does not have the file).

        Parameters
        ----------
        n : int
            A selected time step for data
        """

        # read xy plane data
        with open(self.datadir / "remap" / "vl" / f"vl_xy.dac.{n:08d}", "rb") as f:
            vl = np.fromfile(
                f, self.endian + "f", self.m2d_xy * self.ix * self.jx
            ).reshape((self.ix, self.jx, self.m2d_xy), order="F")

        for m in range(self.m2d_xy):
            self.__dict__[self.cl[m]] = vl[:, :, m]

        # read xz plane data
        with open(self.datadir / "remap" / "vl" / f"vl_xz.dac.{n:08d}", "rb") as f:
            vl = np.fromfile(
                f, self.endian + "f", self.m2d_xz * self.ix * self.kx
            ).reshape((self.ix, self.kx, self.m2d_xz), order="F")

        for m in range(self.m2d_xz):
            self.__dict__[self.cl[m + self.m2d_xy]] = vl[:, :, m]

        # read flux related value
        with open(self.datadir / "remap" / "vl" / f"vl_flux.dac.{n:08d}", "rb") as f:
            vl = np.fromfile(
                f, self.endian + "f", self.m2d_flux * (self.ix + 1) * self.jx
            ).reshape((self.ix + 1, self.jx, self.m2d_flux), order="F")

        for m in range(self.m2d_flux):
            self.__dict__[self.cl[m + self.m2d_xy + self.m2d_xz]] = vl[:, :, m]

        # read mean internal energy density (R2D2plus only)
        self.read_et(n)

        # 度数分布と EM (R2D2plus の量の並び 2 だけ)
        self.read_hist(n)
        self.read_dem(n)

        # read spectra
        #
        # 注意 (2026-08-25): degreeスペクトル (fvxl〜fsel) の定義が
        # R2D2plus (C++版, DEC-258) で変わった。旧Fortran(-DSPEX)は m != 0 の
        # パワーが2倍過剰 (|a0|^2 + 4S)、R2D2plusは正しい定義 (|a0|^2 + 2S)。
        # orderスペクトル (fvxm〜fsem) = |a0|^2 は不変。新旧を混ぜて比べる
        # ときは 新degree = (旧degree + 旧order) / 2 で換算する。
        # 詳細は KNOWN_ISSUES.md「データ定義の変更の周知」。
        if self.geometry == "YinYang":
            with open(
                self.datadir / "remap" / "vl" / f"vl_spex.dac.{n:08d}", "rb"
            ) as f:
                vl = np.fromfile(
                    f, self.endian + "f", self.m2d_spex * self.ix * self.kx // 4
                ).reshape((self.ix, self.kx // 4, self.m2d_spex), order="F")

            for m in range(self.m2d_spex):
                self.__dict__[
                    self.cl[m + self.m2d_xy + self.m2d_xz + self.m2d_flux]
                ] = vl[:, :, m]

    def read_et(self, n):
        """
        Reads mean internal energy density ⟨ρe⟩ (``vl_et.dac``, R2D2plus only).

        ``vl_et.dac`` は R2D2plus (C++版) が 2026-08-31 に追加した独自の
        1変数で、全内部エネルギー密度 (ρ0+ρ1)(e0+e1) の経度方向平均である。
        統計的に定常でないランで ∂z F_tot = −∂t⟨E⟩ の形の流束検査をするのに
        使う (⟨ρ⟩⟨e⟩ 近似は過補正になる。⟨E⟩ の運動・磁気は ekm・emm)。
        形状 (ix, jx)・単精度・Fortran 順は vl_xy と同じ。

        Fortran 版のランにはこのファイルが無いので、無ければ ``self.etm``
        を ``None`` にして黙って戻る (後方互換)。

        Parameters
        ----------
        n : int
            A selected time step for data
        """
        path = self.datadir / "remap" / "vl" / f"vl_et.dac.{n:08d}"
        if not path.exists():
            self.etm = None
            return
        with open(path, "rb") as f:
            self.etm = np.fromfile(
                f, self.endian + "f", self.ix * self.jx
            ).reshape((self.ix, self.jx), order="F")

    # 量の並び 2 (R2D2plus DEC-671) の箱の境界。正本は R2D2plus docs/formats/legacy.md「量の並び 2」
    #: ``hist_te`` の箱の境界 (log10 T、[3, 8) を 0.05 dex、100 箱)
    hist_logte_edges = 3.0 + 0.05 * np.arange(101)
    #: ``hist_ro`` の箱の境界 (log10(ρ/ρ0)、[-6, 2) を 0.1 dex、80 箱)
    hist_logro_edges = -6.0 + 0.1 * np.arange(81)
    #: ``em_x``, ``em_y``, ``em_z`` の箱の境界 (log10 T、[5, 8) を 0.05 dex、60 箱)
    dem_logte_edges = 5.0 + 0.05 * np.arange(61)

    def read_hist(self, n):
        """
        Reads height-dependent histograms of temperature and density (``vl_hist.dac``).

        R2D2plus の量の並び 2 (restart の ``vl_layout = 2``、DEC-671) のランだけが書く。
        各高さで面積の割合 (和 1)。範囲の外は端の箱に入る。T は ``vl_xy`` の ``te`` と
        同じ合成 (表と線形、DEC-651)。球座標・YinYang は出力格子の点を sinθ で重み付けしている。

        - ``self.hist_te`` : (ix, 100)。箱は :py:attr:`hist_logte_edges` (log10 T の [3, 8)、0.05 dex)
        - ``self.hist_ro`` : (ix, 80)。箱は :py:attr:`hist_logro_edges` (log10(ρ/ρ0) の [-6, 2)、0.1 dex)

        ファイルが無ければ両方 ``None`` にして黙って戻る。

        Parameters
        ----------
        n : int
            A selected time step for data (``nd_vl``)
        """
        path = self.datadir / "remap" / "vl" / f"vl_hist.dac.{n:08d}"
        if not path.exists():
            self.hist_te = self.hist_ro = None
            return
        nte = self.hist_logte_edges.size - 1
        nro = self.hist_logro_edges.size - 1
        hist = np.fromfile(path, self.endian + "f", self.ix * (nte + nro)).reshape(
            (self.ix, nte + nro), order="F"
        )
        self.hist_te = hist[:, :nte]
        self.hist_ro = hist[:, nte:]

    def read_dem(self, n):
        """
        Reads emission measure per temperature bin along three lines of sight (``vl_dem.dac``).

        R2D2plus の量の並び 2 のうち、Cartesian で熱伝導があり EOS 表に ``ne`` があるランだけが書く。
        EM = Σ n_e² dl [cm^-5] を log10 T の箱 :py:attr:`dem_logte_edges` ([5, 8)、0.05 dex、60 箱)
        に分けたもの (**箱あたり**の量。DEM(T) [cm^-5 K^-1] にするには箱の幅 ΔT で割る)。
        n_e と T は表 (ρ, s) から引いている。

        名前の最後の文字は**視線の向き** (pyR2D2 の軸、x が鉛直):

        - ``self.em_z`` : (ix, jx, 60)。z 方向の視線 (R2D2plus の C++ では y 方向の視線、ファイルの 1 区画目)
        - ``self.em_y`` : (ix, kx, 60)。y 方向の視線 (C++ では x 方向の視線、2 区画目)
        - ``self.em_x`` : (jx, kx, 60)。鉛直の視線 (上から見た図、3 区画目)

        ファイルが無ければ 3 つとも ``None`` にして黙って戻る。
        強度にするのは :py:func:`pyR2D2.synth.euv.intensity`。

        Parameters
        ----------
        n : int
            A selected time step for data (``nd_vl``)
        """
        path = self.datadir / "remap" / "vl" / f"vl_dem.dac.{n:08d}"
        if not path.exists():
            self.em_x = self.em_y = self.em_z = None
            return
        nb = self.dem_logte_edges.size - 1
        shapes = [(self.ix, self.jx, nb), (self.ix, self.kx, nb), (self.jx, self.kx, nb)]
        sizes = [int(np.prod(sh)) for sh in shapes]
        raw = np.fromfile(path, self.endian + "f")
        if raw.size != sum(sizes):
            raise ValueError(
                f"{path}: {raw.size} values, expected {sum(sizes)} for (ix, jx, kx) = "
                f"({self.ix}, {self.jx}, {self.kx}) and {nb} bins"
            )
        parts = np.split(raw, np.cumsum(sizes)[:-1])
        self.em_z, self.em_y, self.em_x = (a.reshape(sh, order="F") for a, sh in zip(parts, shapes))

    def _update_json_template(
        self,
        output_file=Path(__file__).resolve().parent / "OnTheFly.json",
    ):
        """
        Generate JSON template for pyR2D2.Parameters
        """
        import json

        # Extract attributes from the instance
        current_attributes = {k: "" for k in self.__dict__ if not k.startswith("_")}

        try:
            with open(output_file, "r") as f:
                existing_data = json.load(f)
        except FileNotFoundError:
            existing_data = {}

        updated_data = {**current_attributes, **existing_data}

        # Save the template as a JSON file
        with open(output_file, "w") as f:
            json.dump(updated_data, f, indent=4)

    def _generate_docstring(
        self,
        json_file=Path(__file__).resolve().parent / "OnTheFly.json",
        update_json=False,
    ):
        """
        Generate docstring for pyR2D2.Parameters
        """
        import json

        if update_json:
            self._update_json_template(json_file)

        gene_space = ""
        desc_space = " " * 4

        docstring = "\n"
        docstring += gene_space + "Attributes\n"
        docstring += gene_space + "----------\n"
        try:
            with open(json_file, "r") as f:
                saved_attributes = json.load(f)
        except FileNotFoundError:
            saved_attributes = {}

        # 名前はランの c.dac (d.p.cl) から。read の前は属性が無いランもあるので __dict__ ではなく cl を見る
        # 2 次元のランなど remap/vl の無いランには m2d_* も cl も無い
        p = self.data.p
        m_total = sum(getattr(p, name, 0) for name in ("m2d_xy", "m2d_xz", "m2d_flux"))
        if getattr(p, "geometry", None) == "YinYang":
            m_total += getattr(p, "m2d_spex", 0)
        keys = [str(key).strip() for key in list(getattr(p, "cl", []))[:m_total]]
        keys += ["etm", "hist_te", "hist_ro", "em_x", "em_y", "em_z"]
        for key in dict.fromkeys(keys):
            docstring += gene_space + f"{key} : numpy.ndarray, float32\n"
            docstring += gene_space + desc_space + saved_attributes.get(key, "(no description yet)") + "\n"

        # Data を作るたびに足さない: 元の docstring に付け直す
        cls = self.__class__
        if "_doc_base" not in cls.__dict__:
            cls._doc_base = inspect.cleandoc(cls.__doc__ or "") + "\n"
        cls.__doc__ = cls._doc_base + docstring

    ##############################


class Slice(_BaseReader):
    """
    Class for 2D slice data

    Usage
    -----
    ``d.qs.read(n_slice, direc, n)`` reads slice number ``n_slice`` in direction ``direc``
    (``'x'``, ``'y'`` or ``'z'``) at step ``n``. Then use ``d.qs.ro, d.qs.vx, ...`` (see Attributes).

    Note
    ----
    In R2D2plus runs, ``ro``, ``se``, ``pr`` and ``te`` are perturbations from the background
    ``d.p.ro0``, ``d.p.se0``, ``d.p.pr0``, ``d.p.te0`` (1D in x, margins excluded), as R2D2plus
    writes them; for the compressed format, pyR2D2 computes ``pr`` and ``te`` the same way.
    The total temperature is ``d.p.te0[i] + d.qs.te`` for an x slice (``direc='x'``), where
    ``i = np.argmin(np.abs(d.p.x - d.p.x_slice[n_slice]))`` is the x index of the slice,
    and ``d.p.te0[:, None] + d.qs.te`` for y and z slices (x is the first axis).
    The slice output has no opacity ``op``.

    Important
    ---------
    pyR2D2.Data class can access this class as :code:`pyR2D2.Data.qs`

    Attributes
    ----------
    ro : numpy.ndarray, float32
        density perturbation from ``d.p.ro0`` [g cm^-3] (see Note)
    vx : numpy.ndarray, float32
        x velocity [cm s^-1]. x is the vertical (radial) direction.
    vy : numpy.ndarray, float32
        y velocity [cm s^-1]
    vz : numpy.ndarray, float32
        z velocity [cm s^-1]
    bx : numpy.ndarray, float32
        x (vertical) magnetic field [G]
    by : numpy.ndarray, float32
        y magnetic field [G]
    bz : numpy.ndarray, float32
        z magnetic field [G]
    se : numpy.ndarray, float32
        specific entropy perturbation from ``d.p.se0`` [erg g^-1 K^-1] (see Note)
    ph : numpy.ndarray, float32
        div B cleaning variable [G cm s^-1]
    pr : numpy.ndarray, float32
        pressure perturbation from ``d.p.pr0`` [dyn cm^-2] (see Note)
    te : numpy.ndarray, float32
        temperature perturbation from ``d.p.te0`` [K] (see Note)

    """

    zarr_keys = ["ro", "vx", "vy", "vz", "bx", "by", "bz", "se"]

    def __init__(self, data):
        self.data = data

        for key in self.data.remap_keys + self.data.remap_keys_add[:-1]:
            self.__dict__[key] = None

    def _get_filepath_slice(self, n_slice, direc, n, postfix):
        if self._is_compressed():
            return _compressed.format_path(
                self.datadir,
                self.format_info,
                "slice",
                name=f"qq{direc}{postfix}",
                nd_tau=n,
                n=n_slice + 1,
            )
        return (
            self.datadir / "slice" / f"qq{direc}{postfix}.dac.{n:08d}.{n_slice+1:08d}"
        )

    def _read_compressed(self, n_slice, direc, n):
        """
        新出力形式 (R2D2plus DEC-576) の slice を読む。

        並びは従来と同じ ``(n1, n2, 変数)`` (Fortran 順) で、変数は ``format.toml`` の
        ``slice_variables`` (無ければ ``variables``、R2D2plus DEC-657)。書かれない ``pr``, ``te`` は ``ro``, ``se`` から R2D2plus と同じ
        切り替え付きの式で計算する (R2D2plus は倍精度の状態から作っていたので、
        単精度の ``ro``, ``se`` から作るこちらとは入力の丸めの分だけ違いうる)。
        """
        variables = list(self.format_info["slice_variables"])
        if not variables:
            raise ValueError(
                "this run did not write slices ([output] slice_variables = [], R2D2plus DEC-657)"
            )
        nv = len(variables)
        for postfix in self._get_postfixes():
            if direc == "x":
                if self.geometry == "YinYang":
                    n1, n2 = self.jx_yy + 2 * self.margin, self.kx_yy + 2 * self.margin
                else:
                    n1, n2 = self.jx, self.kx
            elif direc == "y":
                n1, n2 = self.ix, self.kx
            elif direc == "z":
                n1, n2 = self.ix, self.jx
            else:
                raise ValueError("direc should be 'x', 'y', or 'z'")
            with open(self._get_filepath_slice(n_slice, direc, n, postfix), "rb") as f:
                qq = np.fromfile(f, self.endian + "f", nv * n1 * n2)
            qq = qq.reshape((n1, n2, nv), order="F")
            for m, key in enumerate(variables):
                self.__dict__[key + postfix] = qq[:, :, m]

            if "ro" in variables and "se" in variables:
                if direc == "x":
                    # 動径の断面。鉛直位置は断面の座標に一番近い格子点
                    iz = np.argmin(np.abs(self.x - self.x_slice[n_slice]))
                else:
                    iz = np.arange(self.ix).reshape(-1, 1)
                eos = _compressed.compressed_eos(self.data.p)
                for key in ["pr", "te"]:
                    self.__dict__[key + postfix] = eos.slice(
                        key, self.__dict__["ro" + postfix], self.__dict__["se" + postfix], iz
                    )

    def _get_filepath_slice_zarr(self, n, direc):
        return self.datadir / "slice" / "zarr" / direc / f"qq.{n:08d}.zarr"

    def _get_postfixes(self):
        if self.geometry == "YinYang":
            return ["_yin", "_yan"]
        else:
            return [""]

    def xyz_slice_select(self, direc):
        if direc == "x":
            return self.x_slice
        elif direc == "y":
            return self.y_slice
        elif direc == "z":
            return self.z_slice
        else:
            raise ValueError("direc should be 'x', 'y', or 'z'")

    def read(
        self,
        n_slice,
        direc,
        n,
        i0: int = None,
        i1: int = None,
        j0: int = None,
        j1: int = None,
        k0: int = None,
        k1: int = None,
        zarr_flag: bool = False,
        verbose: bool = False,
    ):
        """
        Reads 2D data of slice.
        The data are stored as attributes: ``d.qs.ro``, ``d.qs.vx``, ...

        Parameters
        ----------
        n_slice : int
            index of slice
        direc : str
            slice direction. 'x', 'y', or 'z'
        n : int
            a selected time step for data
        i0, i1 : int, optional
            Starting and ending index for the i dimension, by default None (the whole range)
        j0, j1 : int, optional
            Starting and ending index for the j dimension, by default None (the whole range)
        k0, k1 : int, optional
            Starting and ending index for the k dimension, by default None (the whole range)
        zarr_flag : bool
            If True, read from zarr format instead of binary format. By default, False (read from binary format).
        verbose : bool
            If True, print verbose output. By default, False (no verbose output).
        """

        if i0 is None:
            i0 = 0
        if i1 is None:
            i1 = self.ix
        if j0 is None:
            j0 = 0
        if j1 is None:
            j1 = self.jx
        if k0 is None:
            k0 = 0
        if k1 is None:
            k1 = self.kx

        # 断面を書かないラン (R2D2plus DEC-657、slice_variables = [])
        if self._is_compressed() and not self.format_info["slice_variables"]:
            raise ValueError(
                "this run did not write slices ([output] slice_variables = [], R2D2plus DEC-657)"
            )

        postfixes = self._get_postfixes()

        # check if the files exist
        if not zarr_flag:
            for postfix in postfixes:
                filepath = self._get_filepath_slice(n_slice, direc, n, postfix)
                if not filepath.exists():
                    zarr_flag = True
                    if verbose:
                        print(
                            f"File does not exist at n={n} for slice {direc} with postfix {postfix}."
                        )
                        print("Trying to read from zarr file.")
                    break

        if zarr_flag:
            zarr_filepath = self._get_filepath_slice_zarr(n, direc)
            if not _zarr_zarrzip_exists(zarr_filepath):
                raise FileNotFoundError(
                    f"no slice output at n={n} for slice {direc} (neither the binary files nor {zarr_filepath} exist)"
                )

            self.info = {}
            self.info["x"] = self.x[i0:i1]
            self.info["y"] = self.y[j0:j1]
            self.info["z"] = self.z[k0:k1]
            if direc == "x":
                i0, i1 = n_slice, n_slice + 1
                self.info["x"] = self.x_slice[n_slice]
            elif direc == "y":
                j0, j1 = n_slice, n_slice + 1
                self.info["y"] = self.y_slice[n_slice]
            elif direc == "z":
                k0, k1 = n_slice, n_slice + 1
                self.info["z"] = self.z_slice[n_slice]

            # 入っている配列を全部読む (従来形式を r2d2plus-pack でまとめたものは ph, pr, te も持つ)
            qq = pyR2D2.zarr_util.load(
                zarr_filepath,
                names="all",
                i0=i0,
                i1=i1,
                j0=j0,
                j1=j1,
                k0=k0,
                k1=k1,
            )
            for key, value in qq.items():
                self.__dict__[key] = value.squeeze()

            # 新出力形式の slice には pr, te が無い。元のファイルを読むとき (_read_compressed) と同じく計算する
            if self._is_compressed():
                eos = None
                for postfix in postfixes:
                    if "ro" + postfix not in qq or "se" + postfix not in qq:
                        continue
                    if direc == "x":
                        iz = np.argmin(np.abs(self.x - self.x_slice[n_slice]))
                    else:
                        iz = np.arange(i0, i0 + qq["ro" + postfix].shape[0]).reshape(-1, 1)
                    for key in ["pr", "te"]:
                        if key + postfix in qq:
                            continue
                        if eos is None:
                            eos = _compressed.compressed_eos(self.data.p)
                        self.__dict__[key + postfix] = eos.slice(
                            key, self.__dict__["ro" + postfix], self.__dict__["se" + postfix], iz
                        )
        elif self._is_compressed():
            self._read_compressed(n_slice, direc, n)
        else:
            for postfix in postfixes:
                with open(
                    self._get_filepath_slice(n_slice, direc, n, postfix),
                    "rb",
                ) as f:
                    if direc == "x":
                        if self.geometry == "YinYang":
                            n1, n2 = (
                                self.jx_yy + 2 * self.margin,
                                self.kx_yy + 2 * self.margin,
                            )
                        else:
                            n1, n2 = self.jx, self.kx
                    if direc == "y":
                        n1, n2 = self.ix, self.kx
                    if direc == "z":
                        n1, n2 = self.ix, self.jx
                    qq = np.fromfile(f, self.endian + "f", (self.mtype + 2) * n1 * n2)

                for key, m in zip(
                    self.remap_keys + self.remap_keys_add[:-1], range(self.mtype + 2)
                ):
                    self.__dict__[key + postfix] = qq.reshape(
                        (n1, n2, self.mtype + 2), order="F"
                    )[:, :, m]

            # self.info = {}
            # self.info["direc"] = direc
            # if direc == "x":
            #     slice = self.x_slice
            # if direc == "y":
            #     slice = self.y_slice
            # if direc == "z":
            #     slice = self.z_slice
            # self.info["slice"] = slice[n_slice]
            # self.info["n_slice"] = n_slice

    def compress(
        self,
        n: int,
        direc: str,
        zarr_filepath: str = None,
        i_start: int = None,
        i_size: int = None,
        j_start: int = None,
        j_size: int = None,
        k_start: int = None,
        k_size: int = None,
        keys: list | None = None,
        overwrite: bool = False,
    ):
        """
        Compress 2D slice data into zarr format

        Parameters
        ----------
        n : int
            A selected time step for data
        zarr_filepath : str, optional
            Filepath for the output zarr file, by default None
        direc : str, optional
            Slice direction. 'x', 'y', or 'z', by default "x"
        i_start : int, optional
            Start index for the i dimension, by default None
        i_size : int, optional
            Size of the i dimension, by default None
        j_start : int, optional
            Start index for the j dimension, by default None
        j_size : int, optional
            Size of the j dimension, by default None
        k_start : int, optional
            Start index for the k dimension, by default None
        k_size : int, optional
            Size of the k dimension, by default None
        keys : list, optional
            Keys for the variables to be compressed, by default zarr_keys
        overwrite : bool, optional
            Whether to overwrite the existing zarr file, by default False
        """
        if keys is None:
            keys = self.zarr_keys

        postfixes = self._get_postfixes()

        if zarr_filepath is None:
            zarr_filepath = self._get_filepath_slice_zarr(n, direc)
        else:
            zarr_filepath = Path(zarr_filepath)

        if not overwrite and zarr_filepath.exists():
            print(
                f"File {zarr_filepath} already exists. Set overwrite=True to overwrite it."
            )
            return

        if not direc in ["x", "y", "z"]:
            print(f"Invalid slice direction: {direc}. Must be 'x', 'y', or 'z'.")
            return

        vars_dict, params_dict, chunks3d = self.assemble(
            n, direc, keys, i_start, i_size, j_start, j_size, k_start, k_size
        )
        pyR2D2.zarr_util.save(
            zarr_filepath, vars_dict, params_dict, chunks3d=chunks3d, mode="w"
        )

    def assemble(
        self,
        n: int,
        direc: str,
        keys: list | None = None,
        i_start: int = None,
        i_size: int = None,
        j_start: int = None,
        j_size: int = None,
        k_start: int = None,
        k_size: int = None,
    ):
        """
        Reads all the slices in ``direc`` at step ``n`` from the binary files into
        the arrays that :py:meth:`compress` writes

        Returns
        -------
        vars_dict, params_dict, chunks3d
        """
        if keys is None:
            keys = self.zarr_keys
        postfixes = self._get_postfixes()

        chunk_max = 4096
        if direc == "x":
            i_start, i_size = 0, 1
            if self.geometry == "YinYang":
                chunks3d = (1, min(self.jxg_yy, chunk_max), min(self.kxg_yy, chunk_max))
            else:
                chunks3d = (1, min(self.jx, chunk_max), min(self.kx, chunk_max))
        else:
            i_start = 0 if i_start is None else i_start
            i_size = self.ix if i_size is None else i_size

        if direc == "y":
            j_start, j_size = 0, 1
            chunks3d = (min(self.ix, chunk_max), 1, min(self.kx, chunk_max))
        else:
            j_start = 0 if j_start is None else j_start
            if self.geometry == "YinYang":
                j_size = self.jxg_yy if j_size is None else j_size
            else:
                j_size = self.jx if j_size is None else j_size

        if direc == "z":
            k_start, k_size = 0, 1
            chunks3d = (min(self.ix, chunk_max), min(self.jx, chunk_max), 1)
        else:
            k_start = 0 if k_start is None else k_start
            if self.geometry == "YinYang":
                k_size = self.kxg_yy if k_size is None else k_size
            else:
                k_size = self.kx if k_size is None else k_size

        params_dict = {
            "i_start": i_start,
            "i_size": i_size,
            "j_start": j_start,
            "j_size": j_size,
            "k_start": k_start,
            "k_size": k_size,
        }

        vars_dict = {}
        for key in keys:
            for postfix in postfixes:
                if direc == "x":
                    vars_dict[key + postfix] = np.empty(
                        (len(self.x_slice), j_size, k_size), dtype=np.float32
                    )
                elif direc == "y":
                    vars_dict[key + postfix] = np.empty(
                        (i_size, len(self.y_slice), k_size), dtype=np.float32
                    )
                elif direc == "z":
                    vars_dict[key + postfix] = np.empty(
                        (i_size, j_size, len(self.z_slice)), dtype=np.float32
                    )

        xyz_slice = self.xyz_slice_select(direc)
        for n_slice in range(len(xyz_slice)):
            self.read(n_slice=n_slice, direc=direc, n=n)
            for key in keys:
                for postfix in postfixes:
                    if direc == "x":
                        vars_dict[key + postfix][n_slice, :, :] = self.__dict__[
                            key + postfix
                        ]
                    elif direc == "y":
                        vars_dict[key + postfix][:, n_slice, :] = self.__dict__[
                            key + postfix
                        ]
                    elif direc == "z":
                        vars_dict[key + postfix][:, :, n_slice] = self.__dict__[
                            key + postfix
                        ]

        return vars_dict, params_dict, chunks3d

    def check(
        self,
        n: int,
        direc: str,
        keys: list | None = None,
    ):
        if keys is None:
            keys = self.zarr_keys

        postfixes = self._get_postfixes()
        zarr_filepath = self._get_filepath_slice_zarr(n, direc)
        if not zarr_filepath.exists():
            print(
                f"Zarr file does not exist at n={n} and direc={direc}. Please run Slice.compress() to create it."
            )
            return False

        for key in keys:
            for postfix in postfixes:
                if not key + postfix in pyR2D2.zarr_util.list_vars(zarr_filepath):
                    print(
                        f"Variable {key + postfix} does not exist in zarr file at n={n} and direc={direc}. Please run Slice.compress() to create it."
                    )
                    return False

        xyz_slice = self.xyz_slice_select(direc)
        for postfix in postfixes:
            for n_slice in range(len(xyz_slice)):
                filepath = self._get_filepath_slice(n_slice, direc, n, postfix)
                if not filepath.exists():
                    print(f"File {filepath} does not exist. Anyway you can delete it.")
                    return True

        for n_slice in range(len(xyz_slice)):
            self.read(n_slice=n_slice, direc=direc, n=n, zarr_flag=True)
            qq_copy = {}
            for key in keys:
                for postfix in postfixes:
                    qq_copy[key + postfix] = self.__dict__[key + postfix].copy()

            self.read(n_slice=n_slice, direc=direc, n=n, zarr_flag=False)
            for key in keys:
                for postfix in postfixes:
                    if not np.allclose(
                        qq_copy[key + postfix],
                        self.__dict__[key + postfix],
                        rtol=1e-6,
                        atol=1e-12,
                    ):
                        print(
                            f"Data mismatch for {key + postfix} at slice {n_slice} and direc {direc}."
                        )
                        return False
        print(f"Check passed at n={n} and direc={direc}.")
        return True

    def delete(
        self,
        n: int,
        direc: str,
        force: bool = False,
    ):

        postfixes = self._get_postfixes()
        if force:
            check_flag = True
        else:
            check_flag = self.check(n=n, direc=direc)

        if check_flag:
            xyz_slice = self.xyz_slice_select(direc)
            for n_slice in range(len(xyz_slice)):
                for postfix in postfixes:
                    filepath = self._get_filepath_slice(
                        n_slice, direc, n, postfix=postfix
                    )
                    if filepath.exists():
                        print(f"Deleting {filepath}")
                        filepath.unlink()

    def zip(
        self, n: int, direc: str, overwrite: bool = False, remove_original: bool = False
    ):
        """
        Compress the slice data for a given time step n into a zip file

        Parameters
        ----------
        n : int
            A selected time step for data.
        direc : str
            Slice direction. 'x', 'y', or 'z'.
        overwrite : bool
            If True, overwrite an existing zip file.
        remove_original : bool
            If True, remove the original .zarr directory after verifying that the zip file is equivalent.
        """

        zarr_filepath = self._get_filepath_slice_zarr(n, direc)
        return pyR2D2.zarr_util.zip_zarr(
            zarr_filepath, overwrite=overwrite, remove_original=remove_original
        )


class TwoDimension(_BaseReader):
    """
    Class for 2D data

    Usage
    -----
    ``d.q2.read(n)`` reads the full data of a 2D run at step ``n``.
    Then use ``d.q2.ro, d.q2.se, d.q2.tu, ...`` (see Attributes).
    This reader is for 2D runs only; a 3D run has no such file (use ``d.qf``).

    Note
    ----
    In R2D2plus runs, ``ro``, ``se``, ``pr`` and ``te`` are perturbations from the background
    ``d.p.ro0``, ``d.p.se0``, ``d.p.pr0``, ``d.p.te0`` (1D in x, margins excluded), as R2D2plus
    writes them; for the compressed format, pyR2D2 computes ``pr``, ``te`` and ``op`` from
    ``ro`` and ``se``. The total temperature is ``d.p.te0[:, None] + d.q2.te`` (x is the first axis).
    All arrays have the shape ``(ix, jx)``.

    Important
    ---------
    pyR2D2.Data class can access this class as :code:`pyR2D2.Data.q2`

    Attributes
    ----------
    ro : numpy.ndarray, float32
        density perturbation from ``d.p.ro0`` [g cm^-3] (see Note)
    vx : numpy.ndarray, float32
        x velocity [cm s^-1]. x is the vertical (radial) direction.
    vy : numpy.ndarray, float32
        y velocity [cm s^-1]
    vz : numpy.ndarray, float32
        z velocity [cm s^-1]
    bx : numpy.ndarray, float32
        x (vertical) magnetic field [G]
    by : numpy.ndarray, float32
        y magnetic field [G]
    bz : numpy.ndarray, float32
        z magnetic field [G]
    se : numpy.ndarray, float32
        specific entropy perturbation from ``d.p.se0`` [erg g^-1 K^-1] (see Note)
    pr : numpy.ndarray, float32
        pressure perturbation from ``d.p.pr0`` [dyn cm^-2] (see Note)
    te : numpy.ndarray, float32
        temperature perturbation from ``d.p.te0`` [K] (see Note)
    op : numpy.ndarray, float32
        opacity kappa [cm^2 g^-1], the total value (not a perturbation)
    tu : numpy.ndarray, float32
        optical depth (dimensionless), integrated vertically from the top of the box
    fr : numpy.ndarray, float32
        vertical radiative flux [erg cm^-2 s^-1], positive upward
    """

    def __init__(self, data):
        self.data = data
        self.value_keys = [
            "ro",
            "vx",
            "vy",
            "vz",
            "bx",
            "by",
            "bz",
            "se",
            "pr",
            "te",
            "op",
            "tu",
            "fr",
        ]

        for key in self.value_keys:
            self.__dict__[key] = None

    def read(self, n):
        """
        Reads full data of 2D calculation
        The data are stored as attributes: ``d.q2.ro``, ``d.q2.tu``, ...

        Parameters
        ----------
        n : int
            A selected time step for data
        """

        ### Only when memory is not allocated
        ### and the size of array is different
        ### memory is allocated
        memflag = True
        if self.ro is not None:
            memflag = self.ro.shape != (self.ix, self.jx)
        if self.ro is None or memflag:
            for key in self.value_keys:
                self.__dict__[key] = np.zeros((self.ix, self.jx))

        if self._is_compressed():
            self._read_compressed(n)
            return

        dtype = np.dtype(
            [("qq", self.endian + str((self.mtype + 5) * self.ix * self.jx) + "f")]
        )
        with open(self.datadir / "remap" / "qq" / f"qq.dac.{n:08d}", "rb") as f:
            qq = np.fromfile(f, dtype=dtype, count=1)

        # 1 セル mtype + 5 個: ro..se(ph は pr で上書き), te, op, tu, fr, 未使用。
        # Fortran 版 remap2d.F90 も R2D2plus も同じ並び。
        qq = qq["qq"].reshape((self.mtype + 5, self.ix, self.jx), order="F")
        for m, key in enumerate(self.value_keys):
            self.__dict__[key] = qq[m, :, :]


    def _read_compressed(self, n):
        """
        新出力形式 (R2D2plus DEC-576) の 2D remap を読む。

        並びは従来と同じ ``(変数, ix, jx)`` (Fortran 順) で、変数は ``format.toml``
        の ``variables`` + ``remap_2d_extra`` (``tu``, ``fr``)。書かれない ``pr``,
        ``te``, ``op`` は R2D2plus の従来形式と同じく**切り替え無しの表の値**
        (``pr``, ``te`` は背景を引いた摂動) を ``ro``, ``se`` から計算する。
        """
        info = self.format_info
        names = list(info["variables"]) + list(info["remap_2d_extra"])
        nv = len(names)
        path = _compressed.format_path(self.datadir, info, "remap_2d", nd=n)
        with open(path, "rb") as f:
            qq = np.fromfile(f, self.endian + "f", nv * self.ix * self.jx)
        qq = qq.reshape((nv, self.ix, self.jx), order="F")
        for m, key in enumerate(names):
            self.__dict__[key] = qq[m, :, :]
        if "ro" in names and "se" in names:
            eos = _compressed.compressed_eos(self.data.p)
            iz = np.arange(self.ix).reshape(-1, 1)
            for key in ["pr", "te", "op"]:
                if key not in names:
                    self.__dict__[key] = eos.remap2d(key, self.ro, self.se, iz)


class ModelS(_BaseReader):
    """
    Class for Model S based stratification data

    Usage
    -----
    ``d.ms.read()`` reads the stratification from ``input_data``. Then use ``d.ms.<name>``.
    """

    def __init__(self, data):
        self.data = data

    def read(self):
        """
        Reads Model S based stratification data
        """

        with open(self.datadir.parent / "input_data" / "params.txt", "r") as f:
            self.__dict__["ix"] = int(f.read())

        endian = ">"
        dtype = np.dtype(
            [
                ("head", endian + "i"),
                ("x", endian + str(self.ix) + "d"),
                ("pr0", endian + str(self.ix) + "d"),
                ("ro0", endian + str(self.ix) + "d"),
                ("te0", endian + str(self.ix) + "d"),
                ("se0", endian + str(self.ix) + "d"),
                ("en0", endian + str(self.ix) + "d"),
                ("op0", endian + str(self.ix) + "d"),
                ("tu0", endian + str(self.ix) + "d"),
                ("dsedr0", endian + str(self.ix) + "d"),
                ("dtedr0", endian + str(self.ix) + "d"),
                ("dprdro", endian + str(self.ix) + "d"),
                ("dprdse", endian + str(self.ix) + "d"),
                ("dtedro", endian + str(self.ix) + "d"),
                ("dtedse", endian + str(self.ix) + "d"),
                ("dendro", endian + str(self.ix) + "d"),
                ("dendse", endian + str(self.ix) + "d"),
                ("gx", endian + str(self.ix) + "d"),
                ("kp", endian + str(self.ix) + "d"),
                ("cp", endian + str(self.ix) + "d"),
                ("tail", endian + "i"),
            ]
        )
        with open(self.datadir.parent / "input_data" / "value_cart.dac", "rb") as f:
            qq = np.fromfile(f, dtype=dtype, count=1)

        for key in qq.dtype.names:
            if qq[key].size == self.ix:
                self.__dict__[key] = qq[key].reshape((self.ix), order="F")


class _BasePrevAftr(_BaseReader):
    """
    Base class for previous and after time step data
    """

    prev_aftr_kind = ["ro", "vx", "vy", "vz", "bx", "by", "bz", "se"]

    def __init__(self, data):
        self.data = data
        if not hasattr(self.data, "ib_rte_bot"):
            self.ib_rte_bot = 0
        self.ix_prev_aftr = (self.ix0 - self.ib_rte_bot) * self.nx
        # 初回の read で _allocate_prev_aftr_qq が self.ro を参照するので、
        # 未確保であることを示す None を置いておく (無いと AttributeError だった)
        for key in self.prev_aftr_kind:
            self.__dict__[key] = None

    def _allocate_prev_aftr_qq(self, dtype):
        """
        Allocate memory for previous and after time step data

        Parameters
        ----------
        dtype : data type
            Data type for allocation
        """
        memflag = True
        if self.ro is not None:
            memflag = not self.ro.shape == (self.ix_prev_aftr, self.jx, self.kx)
        if self.ro is None or memflag:
            for key in self.prev_aftr_kind:
                self.__dict__[key] = np.zeros(
                    (self.ix_prev_aftr, self.jx, self.kx), dtype=dtype
                )

    def _dtype_prev_aftr_qq(self, kind):
        """
        Data type for previous and after time step data

        Parameters
        ----------
        kind : str
            Data type kind for dtype
        """
        return np.dtype(
            [
                (
                    "qq",
                    self.endian
                    + str(self.nx * self.ny * self.nz * len(self.prev_aftr_kind))
                    + kind,
                )
            ]
        )

    def _get_filepath_prev_aftr_qq(self, n, n_prev_aftr, np0, prev_aftr):
        """
        Filepath for previous and after time step data

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev_aftr : int
            A selected previous or after time step for data
        np0 : int
            A selected MPI process number
        """
        if self._is_compressed():
            # 新出力形式 (R2D2plus DEC-576): 単精度の r2d2plus-z
            return _compressed.format_path(
                self.datadir,
                self.format_info,
                prev_aftr,
                rank=int(np0),
                nd=n,
                index=n_prev_aftr,
            )

        cnou = "{0:05d}".format(np0 // 1000)
        cno = "{0:08d}".format(np0)

        return (
            self.datadir
            / prev_aftr
            / cnou
            / cno
            / f"qq.dac.{n:08d}.{n_prev_aftr:08d}.{cno}"
        )

    def _get_filepath_prev_aftr_zarr(self, n, n_prev_aftr, prev_aftr):
        """
        Filepath for previous and after time step data in zarr format

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev_aftr : int
            A selected previous or after time step for data
        """
        return self.datadir / prev_aftr / "zarr" / f"qq.{n:08d}.{n_prev_aftr:08d}.zarr"

    def _ijk_start_size(
        self,
        i_start: int = None,
        i_size: int = None,
        j_start: int = None,
        j_size: int = None,
        k_start: int = None,
        k_size: int = None,
    ):
        """
        Get start index and size in each direction for previous and after time step data

        Parameters
        ----------
        i_start : int, optional
            Starting index in x-direction
        i_size : int, optional
            Size in x-direction
        j_start : int, optional
            Starting index in y-direction
        j_size : int, optional
            Size in y-direction
        k_start : int, optional
            Starting index in z-direction
        k_size : int, optional
            Size in z-direction

        Returns
        -------
        i_start, i_size, j_start, j_size, k_start, k_size : int
            Start index and size in each direction
        """

        if i_start is None:
            i_start = 0
        if i_size is None:
            i_size = self.ix_prev_aftr - i_start
        if j_start is None:
            j_start = 0
        if j_size is None:
            j_size = self.jx - j_start
        if k_start is None:
            k_start = 0
        if k_size is None:
            k_size = self.kx - k_start

        return i_start, i_size, j_start, j_size, k_start, k_size

    def _read(
        self,
        n: int,
        n_prev_aftr: int,
        zarr_flag: bool = False,
    ):
        """
        Core function to read previous and after time step data

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev_aftr : int
            A selected previous or after time step for data
        Core function to read previous and after time step data

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev_aftr : int
            A selected previous or after time step for data
        """

        for np0 in range(self.npe):
            ib, jb, kb = self.xyz[np0]
            if ib == self.ib_rte_bot:
                filepath = self._get_filepath_prev_aftr_qq(
                    n, n_prev_aftr, np0, prev_aftr=self.prev_aftr
                )

                if not filepath.exists():
                    zarr_flag = True
                    break

        if zarr_flag:
            zarr_filepath = self._get_filepath_prev_aftr_zarr(
                n, n_prev_aftr, prev_aftr=self.prev_aftr
            )

            if not _zarr_zarrzip_exists(zarr_filepath):
                raise FileNotFoundError(
                    f"zarr or zarr.zip file does not exist: {zarr_filepath}"
                )
            qq, params = pyR2D2.zarr_util.load(zarr_filepath, with_attrs=True)

            for key in self.prev_aftr_kind:
                self.__dict__[key] = qq[key]

            self.x_prev_aftr = qq["x"]
            self.y_prev_aftr = qq["y"]
            self.z_prev_aftr = qq["z"]

            for key in params.keys():
                self.__dict__[key] = params[key]
            return

        else:

            self.x_prev_aftr = self.data.x[-self.ix_prev_aftr :]
            self.y_prev_aftr = self.data.y
            self.z_prev_aftr = self.data.z

            if self._is_compressed():
                # 新出力形式は単精度 (従来は倍精度)。値は書かれたとおり単精度で返す。
                for key in self.prev_aftr_kind:
                    self.__dict__[key] = np.zeros(
                        (self.ix_prev_aftr, self.jx, self.kx), dtype=np.float32
                    )
                for np0 in range(self.npe):
                    ib, jb, kb = self.xyz[np0]
                    if ib >= self.ib_rte_bot:
                        ibt = ib - self.ib_rte_bot
                        filepath = self._get_filepath_prev_aftr_qq(
                            n, n_prev_aftr, np0, prev_aftr=self.prev_aftr
                        )
                        _, qqq = _compressed.read_r2d2plus_z(
                            filepath, names=self.prev_aftr_kind
                        )
                        for key in self.prev_aftr_kind:
                            self.__dict__[key][
                                ibt * self.nx : (ibt + 1) * self.nx,
                                jb * self.ny : (jb + 1) * self.ny,
                                kb * self.nz : (kb + 1) * self.nz,
                            ] = qqq[key]
                return

            self._allocate_prev_aftr_qq(dtype=np.float64)
            dtype = self._dtype_prev_aftr_qq(kind="d")

            for np0 in range(self.npe):
                ib, jb, kb = self.xyz[np0]
                if ib >= self.ib_rte_bot:
                    ibt = ib - self.ib_rte_bot

                    filepath = self._get_filepath_prev_aftr_qq(
                        n, n_prev_aftr, np0, prev_aftr=self.prev_aftr
                    )
                    qqq_mem = np.memmap(
                        filename=filepath,
                        dtype=dtype,
                        mode="r",
                        shape=(1,),
                    )
                    qqq = qqq_mem[0]
                    for key, m in zip(
                        self.prev_aftr_kind, range(len(self.prev_aftr_kind))
                    ):
                        self.__dict__[key][
                            ibt * self.nx : (ibt + 1) * self.nx,
                            jb * self.ny : (jb + 1) * self.ny,
                            kb * self.nz : (kb + 1) * self.nz,
                        ] = qqq["qq"].reshape(
                            (self.nx, self.ny, self.nz, len(self.prev_aftr_kind)),
                            order="F",
                        )[
                            :, :, :, m
                        ]

    def _compress(
        self,
        n: int,
        n_prev_aftr: int,
        zarr_filepath: str = None,
        i_start: int = None,
        i_size: int = None,
        j_start: int = None,
        j_size: int = None,
        k_start: int = None,
        k_size: int = None,
        overwrite: bool = False,
    ):
        """
        Core function to compress previous and after time step data into zarr format

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev_aftr : int
            A selected previous or after time step for data
        """

        if zarr_filepath is None:
            zarr_filepath = self._get_filepath_prev_aftr_zarr(
                n, n_prev_aftr, prev_aftr=self.prev_aftr
            )
        else:
            zarr_filepath = Path(zarr_filepath)

        if not overwrite and zarr_filepath.exists():
            print(
                "zarr file ",
                zarr_filepath,
                " already exists. Set overwrite=True to overwrite it.",
            )
            return
        else:

            i_start, i_size, j_start, j_size, k_start, k_size = self._ijk_start_size(
                i_start=i_start,
                i_size=i_size,
                j_start=j_start,
                j_size=j_size,
                k_start=k_start,
                k_size=k_size,
            )

            params_dict = {
                "i_start": i_start,
                "i_size": i_size,
                "j_start": j_start,
                "j_size": j_size,
                "k_start": k_start,
                "k_size": k_size,
            }

            # check if original files exist
            for np0 in range(self.npe):
                ib, jb, kb = self.xyz[np0]
                if ib == self.ib_rte_bot:
                    filepath = self._get_filepath_prev_aftr_qq(
                        n, n_prev_aftr, np0, prev_aftr=self.prev_aftr
                    )

                    if not filepath.exists():
                        print(
                            "Original file does not exist at n=",
                            n,
                            ", ",
                            self.prev_aftr,
                            "=",
                            n_prev_aftr,
                            ". Compression failed.",
                        )
                        return
            self._read(n, n_prev_aftr, zarr_flag=False)

            vars_dict = {}
            for key in self.prev_aftr_kind:
                vars_dict[key] = self.__dict__[key][
                    i_start : i_start + i_size,
                    j_start : j_start + j_size,
                    k_start : k_start + k_size,
                ]

            vars_dict["x"] = self.x_prev_aftr[i_start : i_start + i_size]
            vars_dict["y"] = self.y_prev_aftr[j_start : j_start + j_size]
            vars_dict["z"] = self.z_prev_aftr[k_start : k_start + k_size]

            pyR2D2.zarr_util.save(zarr_filepath, vars_dict, params_dict)

    def check(self, n: int, n_prev_aftr: int):
        """
        Core function to check previous and after time step data files

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev_aftr : int
            A selected previous or after time step for data
        """

        zarr_filepath = self._get_filepath_prev_aftr_zarr(
            n, n_prev_aftr, prev_aftr=self.prev_aftr
        )
        if not zarr_filepath.exists():
            print(f"Zarr file does not exist at n={n}, {self.prev_aftr}={n_prev_aftr}")
            return False

        for np0 in range(self.npe):
            ib, jb, kb = self.xyz[np0]
            if ib == self.ib_rte_bot:
                filepath = self._get_filepath_prev_aftr_qq(
                    n, n_prev_aftr, np0, prev_aftr=self.prev_aftr
                )

                if not filepath.exists():
                    return True

        self._read(n, n_prev_aftr, zarr_flag=False)

        qq_copy = {}
        for key in self.prev_aftr_kind:
            qq_copy[key] = np.copy(self.__dict__[key])

        self._read(n, n_prev_aftr, zarr_flag=True)
        for key in self.prev_aftr_kind:
            qq_copy[key] = qq_copy[key][
                self.i_start : self.i_start + self.i_size,
                self.j_start : self.j_start + self.j_size,
                self.k_start : self.k_start + self.k_size,
            ]

        for key in self.prev_aftr_kind:
            if (abs(qq_copy[key] - self.__dict__[key])).sum() / (
                abs(qq_copy[key]).sum() + 1e-12
            ) > 1.0e-6:
                print(
                    f"Check failed for {key} at n={n}, {self.prev_aftr}={n_prev_aftr}"
                )
                return False
        print(f"Check passed at n={n}, {self.prev_aftr}={n_prev_aftr}")
        return True

    def _delete(self, n: int, n_prev_aftr: int):
        """
        Core function to delete previous and after time step data files

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev_aftr : int
            A selected previous or after time step for data
        """

        for np0 in range(self.npe):
            ib, jb, kb = self.xyz[np0]
            if ib >= self.ib_rte_bot:
                filepath = self._get_filepath_prev_aftr_qq(
                    n, n_prev_aftr, np0, prev_aftr=self.prev_aftr
                )
                if filepath.exists():
                    filepath.unlink()

    def zip(
        self,
        n: int,
        n_prev_aftr: int,
        overwrite: bool = False,
        remove_original: bool = False,
    ):
        """
        Compress previous/after time-step zarr data into a zip file.

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev_aftr : int
            A selected previous or after time step for data
        overwrite : bool
            If True, overwrite an existing zip file.
        remove_original : bool
            If True, remove the original .zarr directory after verifying that the zip file is equivalent
        """

        zarr_filepath = self._get_filepath_prev_aftr_zarr(
            n, n_prev_aftr, prev_aftr=self.prev_aftr
        )
        return pyR2D2.zarr_util.zip_zarr(
            zarr_filepath,
            overwrite=overwrite,
            remove_original=remove_original,
        )


class Previous(_BasePrevAftr):
    """
    Class for the checkpoint just before a time step

    Usage
    -----
    ``d.qp.read(n, n_prev)``. Then use ``d.qp.ro, d.qp.vx, ...``.

    The raw prognostic variables, written so that the radiation can be solved again afterwards:
    ``ro, vx, vy, vz, bx, by, bz, se`` (no ``ph``, ``pr``, ``te`` or ``op``). Meanings and units are
    those of ``d.qf`` (``ro`` and ``se`` are perturbations from the background). float64 in the
    legacy format, float32 in the compressed format.
    """

    prev_aftr = "prev"

    def read(self, n: int, n_prev: int, zarr_flag: bool = False):
        """
        Reads previous time step data

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev : int
            A selected previous time step for data
        zarr_flag : bool
            If True, read from zarr format instead of binary format
        """

        self._read(n, n_prev, zarr_flag=zarr_flag)

    def compress(
        self,
        n: int,
        n_prev: int,
        zarr_filepath: str = None,
        i_start: int = None,
        i_size: int = None,
        j_start: int = None,
        j_size: int = None,
        k_start: int = None,
        k_size: int = None,
        overwrite: bool = False,
    ):
        """
        Compress previous time step data into zarr format

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev : int
            A selected previous time step for data
        zarr_filepath : str
            Filepath for zarr file
        i_start : int, optional
            Starting index in x-direction for compression
        i_size : int, optional
            Size in x-direction for compression
        j_start : int, optional
            Starting index in y-direction for compression
        j_size : int, optional
            Size in y-direction for compression
        k_start : int, optional
            Starting index in z-direction for compression
        """

        self._compress(
            n,
            n_prev,
            zarr_filepath=zarr_filepath,
            i_start=i_start,
            i_size=i_size,
            j_start=j_start,
            j_size=j_size,
            k_start=k_start,
            k_size=k_size,
            overwrite=overwrite,
        )

    def delete(self, n: int, n_prev: int):
        """
        Delete previous time step data files

        Parameters
        ----------
        n : int
            A selected time step for data
        n_prev : int
            A selected previous time step for data
        """

        self._delete(n, n_prev)


class After(_BasePrevAftr):
    """
    Class for the checkpoint just after a time step

    Usage
    -----
    ``d.qa.read(n, n_aftr)``. Then use ``d.qa.ro, d.qa.vx, ...``.

    The raw prognostic variables, written so that the radiation can be solved again afterwards:
    ``ro, vx, vy, vz, bx, by, bz, se`` (no ``ph``, ``pr``, ``te`` or ``op``). Meanings and units are
    those of ``d.qf`` (``ro`` and ``se`` are perturbations from the background). float64 in the
    legacy format, float32 in the compressed format.
    """

    prev_aftr = "aftr"

    def read(self, n: int, n_aftr: int, zarr_flag: bool = False):
        """
        Reads after time step data

        Parameters
        ----------
        n : int
            A selected time step for data
        n_aftr : int
            A selected after time step for data
        zarr_flag : bool
            If True, read from zarr format instead of binary format
        """

        self._read(n, n_aftr, zarr_flag=zarr_flag)

    def compress(
        self,
        n: int,
        n_aftr: int,
        zarr_filepath: str = None,
        i_start: int = None,
        i_size: int = None,
        j_start: int = None,
        j_size: int = None,
        k_start: int = None,
        k_size: int = None,
        overwrite: bool = False,
    ):
        """
        Compress after time step data into zarr format

        Parameters
        ----------
        n : int
            A selected time step for data
        n_aftr : int
            A selected after time step for data
        zarr_filepath : str
            Filepath for zarr file
        i_start : int, optional
            Starting index in x-direction for compression
        i_size : int, optional
            Size in x-direction for compression
        j_start : int, optional
            Starting index in y-direction for compression
        j_size : int, optional
            Size in y-direction for compression
        k_start : int, optional
            Starting index in z-direction for compression
        """

        self._compress(
            n,
            n_aftr,
            zarr_filepath=zarr_filepath,
            i_start=i_start,
            i_size=i_size,
            j_start=j_start,
            j_size=j_size,
            k_start=k_start,
            k_size=k_size,
            overwrite=overwrite,
        )

    def delete(self, n: int, n_aftr: int):
        """
        Delete after time step data files

        Parameters
        ----------
        n : int
            A selected time step for data
        n_aftr : int
            A selected after time step for data
        """

        self._delete(n, n_aftr)
