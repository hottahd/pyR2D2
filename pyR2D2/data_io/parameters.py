import inspect
import os
import pydoc

import numpy as np

import pyR2D2


def _cadence_info(format_info):
    """``format.toml`` の ``output_cadence`` と 4 つの間隔 (無ければ空の dict)。

    R2D2plus は最上位に書く。節の中に書かれていても見つける。
    """
    if not format_info:
        return {}
    if "output_cadence" in format_info:
        return format_info
    for value in format_info.values():
        if isinstance(value, dict) and "output_cadence" in value:
            return value
    return {}


def _read_r2d2plus_table(path):
    """r2d2plus-table 1 (形式の正本は R2D2plus docs/formats/r2d2plus-table.md) を {name: array} で返す。

    ASCIIヘッダ(1行1項目、"end"まで) + パディング + little-endian float64 の
    ペイロード。2次元は行優先 (n_ro, n_se)。
    """
    with open(path, "rb") as f:
        head = f.read(65536).decode("utf-8", errors="replace")
        if not head.startswith("r2d2plus-table 1"):
            raise ValueError(f"{path}: not a r2d2plus-table")
        arrays_decl, offset = [], None
        for line in head.splitlines()[1:]:
            if line == "end":
                break
            key, _, rest = line.partition(" ")
            if key == "array":
                w = rest.split()
                arrays_decl.append((w[0], tuple(int(v) for v in w[1:])))
            elif key == "binary_offset":
                offset = int(rest)
        f.seek(offset)
        out = {}
        for name, shape in arrays_decl:
            n = int(np.prod(shape))
            out[name] = np.fromfile(f, dtype="<f8", count=n).reshape(shape)
    return out


class Parameters:
    """
    Class for managing R2D2 basic parameters
    """

    def __init__(self, data):
        """
        Initialize pyR2D2.Parameters

        Parameters
        ----------
        data : pyR2D2.Data
            Instance of pyR2D2.Data
        """
        from scipy.io import FortranFile

        self.data = data
        # datadir is Path
        self.datadir = data.datadir

        # Time control parameters
        # nd.dac は「nd nd_tau」、出力の間隔が 4 つのラン (R2D2plus output_cadence = 2) は
        # 「nd nd_tau nd_vl nd_slice」(2026-10-31)
        with open(self.datadir / "param" / "nd.dac", "r") as f:
            nn = f.read().split()
            self.nd = int(nn[0])  # current maximum time step
            self.nd_tau = int(nn[1])  # current maximum time step for tau
            self._nd_extra = [int(v) for v in nn[2:4]]

        # data/time/tau のファイルの数を数え、nd_tauと比較して大きい方をnd_tauとする
        if os.path.isdir(self.datadir / "time" / "tau"):
            self.nd_tau = max(
                len(os.listdir(self.datadir / "time" / "tau")) - 1, self.nd_tau
            )

        # Read basic parameters
        with open(self.datadir / "param" / "params.dac", "r") as f:
            for line in f:
                parts = line.split()
                # 値が空の行がありうる (SERVER を指定せずに走らせると
                # "                     server c" のように値が空文字になる)。
                # その場合 parts は 2 つしか無いので、値を "" として扱う。
                if len(parts) == 2:
                    parts = [""] + parts
                elif len(parts) < 2:
                    continue
                key = parts[1]
                value = parts[0]
                value_type = parts[2]

                if value_type == "i":  # integer
                    self.__dict__[key] = int(value)
                elif value_type == "d":  # double
                    self.__dict__[key] = float(value)
                elif value_type == "c":  # character
                    self.__dict__[key] = value
                elif value_type == "l":
                    if value == "F":
                        self.__dict__[key] = False
                    else:
                        self.__dict__[key] = True

        # self.rstarのない場合はself.rstar = pyR2D2.constant.RSUN
        if "rstar" not in self.__dict__:
            self.rstar = pyR2D2.constant.RSUN
        if "lstar" not in self.__dict__:
            self.lstar = pyR2D2.constant.LSUN

        # remapで出力している変数の種類
        self.remap_keys = ["ro", "vx", "vy", "vz", "bx", "by", "bz", "se", "ph"]
        self.remap_keys_add = ["pr", "te", "op"]

        # transform endiant for python
        if self.swap == 0:  # little
            self.endian = "<"
        else:
            self.endian = ">"

        # MPI information
        f = FortranFile(self.datadir / "param" / "xyz.dac", "r")
        shape = (self.ix0 * self.jx0 * self.kx0, 3)
        self.xyz = f.read_reals(dtype=np.int32).reshape(shape, order="F")

        ## number of grid in each direction
        self.ix = self.ix0 * self.nx
        self.jx = self.jx0 * self.ny
        self.kx = self.kx0 * self.nz

        self.ixg = self.ix + 2 * self.margin * (self.xdcheck - 1)
        self.jxg = self.jx + 2 * self.margin * (self.ydcheck - 1)
        self.kxg = self.kx + 2 * self.margin * (self.zdcheck - 1)

        # read background variables
        dtype = np.dtype(
            [
                (
                    "head",
                    self.endian + "i",
                ),
                ("x", self.endian + "d", (self.ixg,)),
                ("y", self.endian + "d", (self.jxg,)),
                ("z", self.endian + "d", (self.kxg,)),
                ("pr0", self.endian + "d", (self.ixg,)),
                ("te0", self.endian + "d", (self.ixg,)),
                ("ro0", self.endian + "d", (self.ixg,)),
                ("se0", self.endian + "d", (self.ixg,)),
                ("en0", self.endian + "d", (self.ixg,)),
                ("op0", self.endian + "d", (self.ixg,)),
                ("tu0", self.endian + "d", (self.ixg,)),
                ("dsedr0", self.endian + "d", (self.ixg,)),
                ("dtedr0", self.endian + "d", (self.ixg,)),
                ("dprdro", self.endian + "d", (self.ixg,)),
                ("dprdse", self.endian + "d", (self.ixg,)),
                ("dtedro", self.endian + "d", (self.ixg,)),
                ("dtedse", self.endian + "d", (self.ixg,)),
                ("dendro", self.endian + "d", (self.ixg,)),
                ("dendse", self.endian + "d", (self.ixg,)),
                ("gx", self.endian + "d", (self.ixg,)),
                ("cp", self.endian + "d", (self.ixg,)),
                ("fa", self.endian + "d", (self.ixg,)),
                ("sa", self.endian + "d", (self.ixg,)),
                ("xi", self.endian + "d", (self.ixg,)),
                ("tail", self.endian + "i"),
            ]
        )
        with open(self.datadir / "param" / "back.dac", "rb") as f:
            back = np.fromfile(f, dtype=dtype, count=1)

        # marginも含んだ座標
        self.xg = back["x"].reshape((self.ixg), order="F")
        self.yg = back["y"].reshape((self.jxg), order="F")
        self.zg = back["z"].reshape((self.kxg), order="F")

        # fluxはi+1/2で定義するので、そのための座標を定義
        self.x_flux = np.zeros(self.ix + 1)
        for i in range(0, self.ix + 1):
            self.x_flux[i] = 0.5 * (
                self.xg[i + self.margin] + self.xg[i + self.margin - 1]
            )

        self.ro0g = back["ro0"].reshape((self.ixg), order="F")
        self.se0g = back["se0"].reshape((self.ixg), order="F")

        for key in back.dtype.names:
            if back[key].size == self.ixg:
                self.__dict__[key] = back[key].reshape((self.ixg), order="F")[
                    self.margin : self.ixg - self.margin
                ]
            elif back[key].size == self.jxg:
                self.__dict__[key] = back[key].reshape((self.jxg), order="F")[
                    self.margin : self.jxg - self.margin
                ]
            elif back[key].size == self.kxg:
                self.__dict__[key] = back[key].reshape((self.kxg), order="F")[
                    self.margin : self.kxg - self.margin
                ]

        self.xr = self.x / self.rstar

        if self.geometry == "YinYang":
            # original geometry in Yin-Yang grid
            self.jx_yy = self.jx
            self.kx_yy = self.kx

            self.jxg_yy = self.jx + 2 * self.margin
            self.kxg_yy = self.kx + 2 * self.margin

            self.y_yy = self.y - 0.5 * (self.y[1] - self.y[0])
            self.z_yy = self.z - 0.5 * (self.z[1] - self.z[0])

            self.yg_yy = self.yg
            self.zg_yy = self.zg

            # converted spherical geometry
            self.jx = self.jx * 2
            self.kx = self.jx * 2

            dy = np.pi / self.jx
            dz = 2 * np.pi / self.kx

            y = np.zeros(self.jx)
            z = np.zeros(self.kx)

            y[0] = 0.5 * dy
            z[0] = 0.5 * dz - np.pi

            for j in range(1, self.jx):
                y[j] = y[j - 1] + dy

            for k in range(1, self.kx):
                z[k] = z[k - 1] + dz

            self.y = y
            self.z = z

        if self.zdcheck == 2:
            dimension = "3d"
        else:
            dimension = "2d"

        ##############################
        # read value information
        if dimension == "3d":
            with open(self.datadir / "remap" / "vl" / "c.dac", "r") as f:
                value = f.read().split()
                self.m2d_xy = int(value[0])
                self.m2d_xz = int(value[1])
                self.m2d_flux = int(value[2])
                if self.geometry == "YinYang":
                    self.m2d_spex = int(value[3])
                del value[0:3]
                if self.geometry == "YinYang":
                    del value[0]
                self.cl = list(map(str.strip, value))  ## strip space from character

            ##############################
            # read mpi information for remap
            dtyp = np.dtype(
                [
                    ("iss", self.endian + str(self.npe) + "i4"),
                    ("iee", self.endian + str(self.npe) + "i4"),
                    ("jss", self.endian + str(self.npe) + "i4"),
                    ("jee", self.endian + str(self.npe) + "i4"),
                    ("iixl", self.endian + str(self.npe) + "i4"),
                    ("jjxl", self.endian + str(self.npe) + "i4"),
                    ("np_ijr", self.endian + str(self.ixr * self.jxr) + "i4"),
                    ("ir", self.endian + str(self.npe) + "i4"),
                    ("jr", self.endian + str(self.npe) + "i4"),
                    ("i2ir", self.endian + str(self.ixg) + "i4"),
                    ("j2jr", self.endian + str(self.jxg) + "i4"),
                ]
            )

            with open(self.datadir / "remap" / "remap_info.dac", "rb") as f:
                mpi = np.fromfile(f, dtype=dtyp, count=1)

            for key in mpi.dtype.names:
                if key == "np_ijr":
                    self.__dict__[key] = mpi[key].reshape(
                        (self.ixr, self.jxr), order="F"
                    )
                else:
                    self.__dict__[key] = mpi[key].reshape((mpi[key].size), order="F")

            self.i2ir = self.i2ir[self.margin : self.ixg - self.margin]
            self.j2jr = self.j2jr[self.margin : self.jxg - self.margin]

            self.iss = self.iss - 1
            self.iee = self.iee - 1
            self.jss = self.jss - 1
            self.jee = self.jee - 1

            # 断面を書かないラン (R2D2plus DEC-657) では slice/ や params.dac が無い
            if os.path.isfile(self.datadir / "slice" / "params.dac"):
                with open(self.datadir / "slice" / "params.dac", "r") as f:
                    line = f.readline()
                    while line:
                        self.__dict__[line.split()[1]] = int(line.split()[0])
                        line = f.readline()

                dtype = np.dtype(
                    [
                        ("x_slice", (self.endian + "d", (self.nx_slice,))),
                        ("y_slice", (self.endian + "d", (self.ny_slice,))),
                        ("z_slice", (self.endian + "d", (self.nz_slice,))),
                    ]
                )
                with open(self.datadir / "slice" / "slice.dac", "rb") as f:
                    slice = np.fromfile(f, dtype=dtype)

                    self.x_slice = slice["x_slice"].reshape(self.nx_slice, order="F")
                    self.y_slice = slice["y_slice"].reshape(self.ny_slice, order="F")
                    self.z_slice = slice["z_slice"].reshape(self.nz_slice, order="F")

        # read equation of state
        self.read_eos_table()

        # 出力形式 (R2D2plus DEC-576)。param/format.toml が無ければ従来形式。
        # 新形式 ("compressed") は pr/te/op を書かないので、読むときに EOS 表
        # (param/eos_table.tbl) から計算する。その表をここで読んでおく。
        from .compressed import read_format_toml

        self.format_info = read_format_toml(self.datadir)
        if self.format_info is None:
            self.output_format = "legacy"
        else:
            self.output_format = self.format_info.get("format", "legacy")
            # 表を使わないラン (deep の線形 EOS) は eos_table = "" を書く。空の名前を
            # つなぐと param/ そのものになるので、ファイルのときだけ読む。
            name = self.format_info.get("eos_table", "")
            if self.output_format == "compressed" and name:
                table = self.datadir / "param" / name
                if table.is_file():
                    self.read_eos_table(table)

        self._set_output_cadence()

        # read original data
        if os.path.exists(self.datadir / "cont_log.txt"):
            with open(self.datadir / "cont_log.txt") as f:
                self.origin = f.readlines()[6][-11:-7]
        else:
            self.origin = "N/A"

        self._generate_docstring()

    def _set_output_cadence(self):
        """出力の間隔と番号を 4 つの族 (qq・vl・tau・slice) について揃える。

        R2D2plus の ``output_cadence = 2`` (``param/params.dac``・``param/format.toml``、2026-10-31) のランは、3D (remap/qq)・
        水平平均など (remap/vl)・tau・slice が別々の間隔 ``dtout``・``dtout_vl``・``dtout_tau``・``dtout_slice``
        と番号 ``nd``・``nd_vl``・``nd_tau``・``nd_slice`` を持ち、時刻は ``time/mhd``・``time/vl``・
        ``time/tau``・``time/slice`` にある。それより前のラン (``output_cadence = 1``) では vl は 3D と、
        slice は tau と同じ番号・時刻なので、``nd_vl = nd``・``nd_slice = nd_tau`` などとする。
        """
        # 数え方 2 のランは params.dac に output_cadence・dtout_vl・dtout_slice を足し (format = "legacy"
        # のランには format.toml が無い)、compressed のランは format.toml の最上位にも書く
        cadence = _cadence_info(self.format_info)
        self.output_cadence = int(cadence.get("output_cadence", getattr(self, "output_cadence", 1)))
        if self.output_cadence >= 2:
            for key in ("dtout", "dtout_vl", "dtout_tau", "dtout_slice"):
                if key in cadence:
                    self.__dict__[key] = float(cadence[key])
            self.dtout_vl = getattr(self, "dtout_vl", self.dtout)
            self.dtout_slice = getattr(self, "dtout_slice", self.dtout_tau)
            extra = self._nd_extra + [None, None]
            self.nd_vl = extra[0] if extra[0] is not None else self.nd
            self.nd_slice = extra[1] if extra[1] is not None else self.nd_tau
            # nd.dac は「最後に書いた番号」(まだ書いていなければ -1)。time/<族> の番号の方が大きければそちら
            for family, attr in (("vl", "nd_vl"), ("slice", "nd_slice")):
                d = self.datadir / "time" / family
                if d.is_dir():
                    numbers = [int(f.rsplit(".", 1)[-1]) for f in os.listdir(d) if f.rsplit(".", 1)[-1].isdigit()]
                    self.__dict__[attr] = max(numbers + [self.__dict__[attr]])
        else:
            self.dtout_vl = getattr(self, "dtout", None)
            self.dtout_slice = getattr(self, "dtout_tau", None)
            self.nd_vl = self.nd
            self.nd_slice = self.nd_tau

    def read_eos_table(self, path=None):
        """
        Read an EoS table (npz) and set the interpolation attributes
        (``log_ro_e``, ``se_e``, ``log_pr_e``, ..., ``dlogro_e``, ``dse_e``).
        表に電子密度 ``ne`` [cm^-3] があれば ``log_ne_e`` も作る
        (``pyR2D2.util.eos_table(d, ro, se, "ne")`` で引ける。R2D2plus DEC-671)。

        Parameters
        ----------
        path : str or pathlib.Path, optional
            npz file to read. 省略時は従来どおり
            ``<run>/input_data/eos_table_sero.npz`` を探し、無ければ黙って
            何もしない (Fortran ランの従来挙動)。

            新出力形式 (``param/format.toml`` が ``format = "compressed"``、
            R2D2plus DEC-576) のランでは、出力に同梱された
            ``param/eos_table.tbl`` を :py:class:`pyR2D2.Data` が自動で読む
            (pr/te/op はこの表から計算する)。

            **R2D2plus (C++版) の従来形式のランはランディレクトリに input_data を
            持たない**ので、省略時はEOS属性が設定されない。使った表は設定
            toml の ``eos_table`` キーと run.log に絶対パスで残っているから、
            その npz 版を明示的に渡すこと。例::

                data.p.read_eos_table(
                    "/scr/.../R2D2plus/input_data/eos_table_sero_a2ext.npz")

            表の寸法と刻みはファイルから取るので、A2 拡張表 (177x166、
            旧 128x128 の同刻み延長。R2D2plus DEC-279/283) もそのまま読める。
            拡張 npz は旧表と重なる範囲でビット同一であることを確認済み
            (op だけは旧表で Inf だった OPAL 域外 2074 セルが解析値で
            埋まっている)。
        """
        if path is None:
            path = self.datadir.parent / "input_data" / "eos_table_sero.npz"
            if not os.path.exists(path):
                return

        # r2d2plus-table (単一ファイルの自己記述形式、R2D2plus DEC-432)。
        # npz と同じキーの dict にして下の共通処理へ流す。
        with open(path, "rb") as f:
            magic = f.read(15)
        if magic == b"r2d2plus-table ":
            eos_d = _read_r2d2plus_table(path)
        else:
            eos_d = np.load(path)
        # 新出力形式の pr/te/op の計算 (data_io/compressed.py) が生の表を読み直す
        self.eos_table_path = str(path)
        self.__dict__.pop("_compressed_eos", None)
        self.log_ro_e = eos_d["ro"]  # density is defined in logarithmic scale
        self.se_e = eos_d["se"]
        self.ix_e = len(self.log_ro_e)
        self.jx_e = len(self.se_e)

        self.log_pr_e = np.log(eos_d["pr"] + 1.0e-200)
        self.log_en_e = np.log(eos_d["en"] + 1.0e-200)
        self.log_te_e = np.log(eos_d["te"] + 1.0e-200)
        self.log_op_e = np.log(eos_d["op"] + 1.0e-200)
        self.log_dprdro_e = np.log(eos_d["dprdro"] + 1.0e-200)
        # 電子密度 ne [cm^-3] は任意の配列 (R2D2plus DEC-671、R2D2plus-input の
        # stratification_eos/add_electron_density.py が足す)。無い表では属性を作らない
        if "ne" in eos_d:
            self.log_ne_e = np.log(eos_d["ne"] + 1.0e-200)
        else:
            self.__dict__.pop("log_ne_e", None)

        self.dlogro_e = self.log_ro_e[1] - self.log_ro_e[0]
        self.dse_e = self.se_e[1] - self.se_e[0]

    def yinyang_setup(self):
        """
        YinYangSet function sets up the YinYang geometry for
        YinYang direct plot.
        """
        if self.geometry == "YinYang":
            if not "Z_yy" in self.__dict__:
                self.Z_yy, self.Y_yy = np.meshgrid(self.z_yy, self.y_yy)
                self.Zg_yy, self.Yg_yy = np.meshgrid(self.zg_yy, self.yg_yy)

                # Geometry in Yang grid
                self.Yo_yy = np.arccos(np.sin(self.Y_yy) * np.sin(self.Z_yy))
                self.Zo_yy = np.arcsin(np.cos(self.Y_yy) / np.sin(self.Yo_yy))

                self.Yog_yy = np.arccos(np.sin(self.Yg_yy) * np.sin(self.Zg_yy))
                self.Zog_yy = np.arcsin(np.cos(self.Yg_yy) / np.sin(self.Yog_yy))

                sct = np.sin(self.Y_yy) * np.cos(self.Z_yy)
                sco = -np.sin(self.Yo_yy) * np.cos(self.Zo_yy)

                sctg = np.sin(self.Yg_yy) * np.cos(self.Zg_yy)
                scog = -np.sin(self.Yog_yy) * np.cos(self.Zog_yy)

                tmp = sct * sco < 0
                self.Zo_yy[tmp] = np.sign(self.Zo_yy[tmp]) * np.pi - self.Zo_yy[tmp]

                tmp = sctg * scog < 0
                self.Zog_yy[tmp] = np.sign(self.Zog_yy[tmp]) * np.pi - self.Zog_yy[tmp]

    def summary(self):
        """
        Show pyR2D2.Parameter summary.
        """

        RED = "\033[31m"
        END = "\033[0m"

        print(RED + "### Star information ###" + END)
        if "mstar" in self.__dict__:
            print(
                "mstar = ", "{:.2f}".format(self.mstar / pyR2D2.constant.MSUN) + " msun"
            )
        if "astar" in self.__dict__:
            print("astar = ", "{:.2e}".format(self.astar) + " yr")

        print("")
        if self.geometry == "Cartesian":
            print(RED + "### calculation domain ###" + END)
            print(
                "xmax - rstar = ",
                "{:6.2f}".format((self.xmax - self.rstar) * 1.0e-8),
                "[Mm], xmin - rstar = ",
                "{:6.2f}".format((self.xmin - self.rstar) * 1.0e-8),
                "[Mm]",
            )
            print(
                "ymax         = ",
                "{:6.2f}".format(self.ymax * 1.0e-8),
                "[Mm], ymin         = ",
                "{:6.2f}".format(self.ymin * 1.0e-8),
                "[Mm]",
            )
            print(
                "zmax         = ",
                "{:6.2f}".format(self.zmax * 1.0e-8),
                "[Mm], zmin         = ",
                "{:6.2f}".format(self.zmin * 1.0e-8),
                "[Mm]",
            )

        if self.geometry == "Spherical":
            pi2rad = 180 / np.pi
            print("### calculation domain ###")
            print(
                "xmax - rstar = ",
                "{:6.2f}".format((self.xmax - self.rstar) * 1.0e-8),
                "[Mm],  xmin - rstar = ",
                "{:6.2f}".format((self.xmin - self.rstar) * 1.0e-8),
                "[Mm]",
            )
            print(
                "ymax        = ",
                "{:6.2f}".format(self.ymax * pi2rad),
                "[rad], ymin        = ",
                "{:6.2f}".format(self.ymin * pi2rad),
                "[rad]",
            )
            print(
                "zmax        = ",
                "{:6.2f}".format(self.zmax * pi2rad),
                "[rad], zmin        = ",
                "{:6.2f}".format(self.zmin * pi2rad),
                "[rad]",
            )

        if self.geometry == "YinYang":
            pi2rad = 180 / np.pi
            print("### calculation domain ###")
            print(
                "xmax - rstar = ",
                "{:6.2f}".format((self.xmax - self.rstar) * 1.0e-8),
                "[Mm],  xmin - rstar = ",
                "{:6.2f}".format((self.xmin - self.rstar) * 1.0e-8),
                "[Mm]",
            )
            print("Yin-Yang grid is used to cover the whole sphere")

        print("")
        print(RED + "### number of grid ###" + END)
        print("(ix,jx,kx)=(", self.ix, ",", self.jx, ",", self.kx, ")")

        print("")
        print(RED + "### calculation time ###" + END)
        if self.output_cadence >= 2:
            # 4 つの族が別々の間隔と番号を持つ (R2D2plus output_cadence = 2)
            for family, nd, dt in (
                ("qq", "nd", "dtout"),
                ("vl", "nd_vl", "dtout_vl"),
                ("tau", "nd_tau", "dtout_tau"),
                ("slice", "nd_slice", "dtout_slice"),
            ):
                print(f"{family:5s} {nd} = {getattr(self, nd)}  {dt} = {getattr(self, dt):g} s")
        else:
            print("time step (nd) =", self.nd)
            print("time step (nd_tau) =", self.nd_tau)
            every = self.data.three_d_every_values() if hasattr(self.data, "three_d_every_values") else []
            if any(k != 1 for k in every):
                steps = self.data.qq_steps()
                print(f"3D (qq) steps = {len(steps)} (three_d_every = {', '.join(str(k) for k in every)})")
        t = self.data.time_read(self.nd, verbose=False)
        print("time =", "{:.2f}".format(t / 3600), " [hour]")

    def _update_json_template(
        self,
        output_file=os.path.dirname(os.path.abspath(__file__))
        + "/"
        + "parameters.json",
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
        json_file=os.path.dirname(os.path.abspath(__file__)) + "/" + "parameters.json",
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

        docstring = ""
        docstring += "\n"
        docstring += gene_space + "Attributes\n"
        docstring += gene_space + "----------\n"
        try:
            with open(json_file, "r") as f:
                saved_attributes = json.load(f)
        except FileNotFoundError:
            saved_attributes = {}
        for key in self.__dict__.keys():
            if key.startswith("_"):
                continue
            value_type = type(self.__dict__[key])
            type_name = (
                value_type.__name__
                if value_type.__module__ == "builtins"
                else f"{value_type.__module__}.{value_type.__name__}"
            )
            # pathlib._local.PosixPath など、実装によって変わる名前は出さない
            if isinstance(self.__dict__[key], os.PathLike):
                type_name = "pathlib.Path"

            docstring += gene_space + f"{key} : {type_name}\n"
            docstring += (
                gene_space + desc_space + (saved_attributes.get(key) or "(no description yet)") + "\n"
            )
        # Data を作るたびに足さない (2026-12-03 まで Attributes が重なっていた): 元の docstring に付け直す
        cls = self.__class__
        if "_doc_base" not in cls.__dict__:
            cls._doc_base = inspect.cleandoc(cls.__doc__ or "") + "\n"
        cls.__doc__ = cls._doc_base + docstring
