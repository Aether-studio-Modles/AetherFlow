"""三维并行的 rank 布局：映射往返、组划分、非法输入。

判据只有两条：

- **映射可逆**：``decompose(rank_of(d, t, p)) == (d, t, p)`` 对整个
  ``world_size`` 成立；布局错了会在这里暴露，而不是等到训练不收敛。
- **组划分是划分**：每个 rank 的三组都包含自己、大小等于对应维度、
  组内位置与成员顺序一致；``pp`` 组必须连续（段间 P2P 依赖这条）。

其余用例覆盖"非法计划在构造期就失败"：0 / 负数 / bool / 浮点 / 字符串、
越界 rank、越界坐标、未知组名。
"""

import unittest

from aetherflow.train.parallel_plan import ParallelGroup, ParallelPlan


class LayoutTest(unittest.TestCase):
    """rank ↔ 坐标的往返与布局方向。"""

    def test_world_size(self):
        plan = ParallelPlan(dp=2, tp=3, pp=4)
        self.assertEqual((plan.dp, plan.tp, plan.pp), (2, 3, 4))
        self.assertEqual(plan.world_size, 24)

    def test_round_trip_all_ranks(self):
        plan = ParallelPlan(dp=2, tp=3, pp=2)
        self.assertEqual(plan.world_size, 12)
        for rank in range(plan.world_size):
            coord = plan.decompose(rank)
            self.assertEqual(plan.rank_of(*coord), rank, msg=f"rank={rank}")

    def test_round_trip_all_coords(self):
        plan = ParallelPlan(dp=3, tp=2, pp=2)
        seen = set()
        for dp_rank in range(plan.dp):
            for tp_rank in range(plan.tp):
                for pp_rank in range(plan.pp):
                    rank = plan.rank_of(dp_rank, tp_rank, pp_rank)
                    seen.add(rank)
                    self.assertEqual(
                        plan.decompose(rank), (dp_rank, tp_rank, pp_rank)
                    )
        self.assertEqual(seen, set(range(plan.world_size)))

    def test_rank_layout_puts_pp_innermost(self):
        # rank = dp * (tp*pp) + tp * pp + pp：pp 变化最快、dp 最慢。
        plan = ParallelPlan(dp=2, tp=3, pp=4)
        self.assertEqual(plan.rank_of(1, 2, 3), 1 * 12 + 2 * 4 + 3)
        self.assertEqual(plan.rank_of(0, 0, 1), 1)
        self.assertEqual(plan.decompose(13), (1, 0, 1))

    def test_single_world_degenerates(self):
        plan = ParallelPlan()
        self.assertEqual(plan.world_size, 1)
        self.assertEqual(plan.decompose(0), (0, 0, 0))
        self.assertEqual(plan.rank_of(0, 0, 0), 0)
        for name in ("dp", "tp", "pp"):
            group = plan.group(name, 0)
            self.assertEqual(group.members, (0,))
            self.assertEqual(group.size, 1)
            self.assertEqual(group.position, 0)


class GroupsTest(unittest.TestCase):
    """三组的成员、大小、位置与几何形状。"""

    def test_groups_of_one_rank(self):
        # rank 5 → (dp=0, tp=2, pp=1)，dp=2 / tp=3 / pp=2。
        plan = ParallelPlan(dp=2, tp=3, pp=2)
        self.assertEqual(plan.decompose(5), (0, 2, 1))
        self.assertEqual(plan.dp_group(5), (5, 11))
        self.assertEqual(plan.tp_group(5), (1, 3, 5))
        self.assertEqual(plan.pp_group(5), (4, 5))

        groups = plan.groups(5)
        self.assertEqual(list(groups), ["dp", "tp", "pp"])
        self.assertEqual(groups["dp"].position, 0)
        self.assertEqual(groups["tp"].position, 2)
        self.assertEqual(groups["pp"].position, 1)
        for group in groups.values():
            self.assertIn(5, group.members)

    def test_group_sizes_match_dimensions(self):
        plan = ParallelPlan(dp=3, tp=2, pp=4)
        for rank in range(plan.world_size):
            groups = plan.groups(rank)
            self.assertEqual(groups["dp"].size, 3)
            self.assertEqual(groups["tp"].size, 2)
            self.assertEqual(groups["pp"].size, 4)
            self.assertEqual(
                sorted(groups[name].members[groups[name].position]
                       for name in ("dp", "tp", "pp")),
                [rank, rank, rank],
            )

    def test_pp_group_is_consecutive(self):
        plan = ParallelPlan(dp=2, tp=3, pp=4)
        for rank in range(plan.world_size):
            members = plan.pp_group(rank)
            start = members[0]
            self.assertEqual(members, tuple(range(start, start + plan.pp)))

    def test_dp_group_stride_and_tp_group_stride(self):
        plan = ParallelPlan(dp=3, tp=2, pp=4)
        stride = plan.tp * plan.pp
        for rank in range(plan.world_size):
            dp_rank, tp_rank, _ = plan.decompose(rank)
            dp_base = rank - dp_rank * stride
            tp_base = rank - tp_rank * plan.pp
            dp = plan.dp_group(rank)
            self.assertEqual(dp, tuple(dp_base + i * stride for i in range(plan.dp)))
            tp = plan.tp_group(rank)
            self.assertEqual(tp, tuple(tp_base + i * plan.pp for i in range(plan.tp)))

    def test_dp_groups_partition_all_ranks(self):
        plan = ParallelPlan(dp=2, tp=2, pp=2)
        # 固定 tp / pp 坐标取 dp 组：所有这些组应恰好覆盖全部 rank。
        covered = set()
        for tp_rank in range(plan.tp):
            for pp_rank in range(plan.pp):
                rank = plan.rank_of(0, tp_rank, pp_rank)
                group = plan.dp_group(rank)
                self.assertFalse(covered & set(group))
                covered.update(group)
        self.assertEqual(covered, set(range(plan.world_size)))

    def test_groups_are_immutable(self):
        plan = ParallelPlan(dp=2, tp=2, pp=2)
        group = plan.group("tp", 0)
        with self.assertRaises(Exception):
            group.position = 1


class RejectionTest(unittest.TestCase):
    """非法计划 / 坐标在构造或查询时就报错。"""

    def test_rejects_bad_dimensions(self):
        for kwargs in (
            {"dp": 0},
            {"tp": -1},
            {"pp": 0},
            {"dp": True},
            {"tp": 2.0},
            {"pp": "2"},
        ):
            with self.assertRaises((TypeError, ValueError), msg=str(kwargs)):
                ParallelPlan(**kwargs)

    def test_rejects_bad_rank(self):
        plan = ParallelPlan(dp=2, tp=2, pp=2)
        for rank in (-1, 8, True, 1.0, "1"):
            with self.assertRaises((TypeError, ValueError), msg=repr(rank)):
                plan.decompose(rank)

    def test_rejects_bad_coordinates(self):
        plan = ParallelPlan(dp=2, tp=2, pp=2)
        for args in (
            (2, 0, 0),
            (0, 2, 0),
            (0, 0, 2),
            (-1, 0, 0),
            (True, 0, 0),
            (0.0, 0, 0),
            (0, 0, "0"),
        ):
            with self.assertRaises((TypeError, ValueError), msg=str(args)):
                plan.rank_of(*args)

    def test_rejects_unknown_group_name(self):
        plan = ParallelPlan(dp=2, tp=2, pp=2)
        for name in ("PP", "world", "", 1):
            with self.assertRaises(ValueError, msg=repr(name)):
                plan.group(name, 0)

    def test_parallel_group_checks_its_fields(self):
        with self.assertRaises(ValueError):
            ParallelGroup(name="dp", members=(0, 1), position=2)
        with self.assertRaises(ValueError):
            ParallelGroup(name="dp", members=(0, 0), position=0)
        with self.assertRaises(ValueError):
            ParallelGroup(name="world", members=(0, 1), position=0)
        with self.assertRaises(ValueError):
            ParallelGroup(name="dp", members=(), position=0)

    def test_repr(self):
        plan = ParallelPlan(dp=2, tp=4, pp=8)
        self.assertEqual(
            repr(plan),
            "ParallelPlan(dp=2, tp=4, pp=8, world_size=64)",
        )


if __name__ == "__main__":
    unittest.main()
