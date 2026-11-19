"""gitwt runs the git worktree operations that pin and the worktree registry share."""

from __future__ import annotations

import ast
import os
import shutil
import sys
import time
import types
from pathlib import Path

import pytest
from git_fixtures import git, index_state, init_repo, stale_stat, write

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow" / "_shared" / "scripts"))

import gitwt  # noqa: E402


@pytest.fixture
def repo(tmp_path):
    root = init_repo(tmp_path / "repo")
    write(root, "a.txt", "one\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


def _head(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").strip()


def _registered(repo: Path) -> str:
    return git(repo, "worktree", "list", "--porcelain")


def test_run_git_returns_stdout(repo):
    assert gitwt.run_git(repo, ["rev-parse", "HEAD"]).strip() == _head(repo)


def test_run_git_raises_with_gits_own_message(repo):
    with pytest.raises(gitwt.GitError, match="not-a-ref") as failed:
        gitwt.run_git(repo, ["rev-parse", "--verify", "not-a-ref^{commit}"])
    assert "fatal" in str(failed.value).lower() or "needed a single revision" in str(failed.value), str(failed.value)


def test_run_git_passes_stdin(repo):
    assert (
        gitwt.run_git(repo, ["hash-object", "--stdin"], stdin="hello\n").strip()
        == "ce013625030ba8dba906f756967f9e9ca394464a"
    )


def test_run_git_uses_the_environment_it_is_given(repo, tmp_path):
    env = {**os.environ, "GIT_INDEX_FILE": str(tmp_path / "idx")}
    gitwt.run_git(repo, ["read-tree", "HEAD"], env)
    assert (tmp_path / "idx").is_file(), "The index went to the repository's own file."


def test_git_result_returns_the_failure_instead_of_raising_it(repo):
    code, out, err = gitwt.git_result(repo, ["rev-parse", "--verify", "nope"])
    assert code != 0 and out == "" and err.strip(), (code, out, err)
    assert gitwt.git_result(repo, ["rev-parse", "HEAD"]) == (0, _head(repo) + "\n", "")


def test_git_result_raises_only_when_git_cannot_be_started(tmp_path):
    with pytest.raises(gitwt.GitError, match="could not run"):
        gitwt.git_result(tmp_path / "missing", ["status"])


def test_run_git_failure_names_the_arguments_the_root_and_gits_stderr(repo):
    _, _, err = gitwt.git_result(repo, ["rev-parse", "--verify", "nope"])
    assert err.strip()
    with pytest.raises(gitwt.GitError) as failed:
        gitwt.run_git(repo, ["rev-parse", "--verify", "nope"])
    assert str(failed.value) == f"git rev-parse --verify nope failed in {repo}: {err.strip()}"


def test_git_env_keeps_the_index_and_new_objects_away_from_the_repository(repo, tmp_path):
    env = gitwt.git_env(repo, index_file=tmp_path / "idx", object_dir=tmp_path / "objs")
    assert env["GIT_INDEX_FILE"] == str(tmp_path / "idx")
    sha = gitwt.run_git(repo, ["hash-object", "-w", "--stdin"], env, "only here\n").strip()
    assert (tmp_path / "objs" / sha[:2] / sha[2:]).is_file(), "The object did not go to the object directory."
    assert not (repo / ".git" / "objects" / sha[:2] / sha[2:]).exists(), "The repository's object store was written."
    assert gitwt.run_git(repo, ["cat-file", "-t", sha], env).strip() == "blob", "The repository's objects are hidden."


def test_git_env_without_an_object_directory_leaves_the_object_store_alone(repo, tmp_path):
    env = gitwt.git_env(repo, index_file=tmp_path / "idx")
    assert "GIT_OBJECT_DIRECTORY" not in env or env["GIT_OBJECT_DIRECTORY"] == os.environ.get("GIT_OBJECT_DIRECTORY")


def test_a_held_file_lock_turns_a_second_nonblocking_holder_away(tmp_path):
    lock = tmp_path / "lock"
    with gitwt.file_lock(lock) as first:
        assert first is True
        with gitwt.file_lock(lock, blocking=False) as second:
            assert second is False
    with gitwt.file_lock(lock, blocking=False) as again:
        assert again is True, "The lock was not released."


def test_the_main_checkout_is_listed_first_and_every_linked_worktree_follows(repo, tmp_path):
    linked = tmp_path / "linked"
    detached = tmp_path / "detached"
    git(repo, "worktree", "add", "-q", "-b", "feature", str(linked))
    git(repo, "worktree", "add", "-q", "--detach", str(detached))
    listed = gitwt.list_worktrees(linked)
    assert listed[0].path.resolve() == repo.resolve(), "The main checkout is not first."
    by_path = {entry.path.resolve(): entry for entry in listed}
    assert len(listed) == 3 and set(by_path) == {repo.resolve(), linked.resolve(), detached.resolve()}
    assert by_path[repo.resolve()].branch == git(repo, "branch", "--show-current").strip()
    assert by_path[linked.resolve()].branch == "feature" and by_path[detached.resolve()].branch is None
    assert all(entry.head == _head(repo) for entry in listed)
    assert not any(entry.locked or entry.bare or entry.prunable is not None for entry in listed)


def test_a_locked_worktree_is_listed_as_locked_with_or_without_a_reason(repo, tmp_path):
    plain, reasoned = tmp_path / "plain", tmp_path / "reasoned"
    git(repo, "worktree", "add", "-q", "--detach", str(plain))
    git(repo, "worktree", "add", "-q", "--detach", str(reasoned))
    git(repo, "worktree", "lock", str(plain))
    git(repo, "worktree", "lock", "--reason", "a build was killed", str(reasoned))
    locked = {entry.path.resolve() for entry in gitwt.list_worktrees(repo) if entry.locked}
    assert locked == {plain.resolve(), reasoned.resolve()}


def test_the_main_checkout_is_the_same_from_any_worktree(repo, tmp_path):
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "-q", "--detach", str(linked))
    assert gitwt.main_checkout(repo).resolve() == repo.resolve()
    assert gitwt.main_checkout(linked).resolve() == repo.resolve(), "A linked worktree was taken for the main one."


def test_a_listing_with_no_working_tree_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(gitwt, "run_git", lambda root, args, env=None, stdin=None: "")
    with pytest.raises(gitwt.GitError, match="no working tree"):
        gitwt.main_checkout(tmp_path)


def test_only_a_linked_worktree_has_a_git_file(repo, tmp_path):
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "-q", "--detach", str(linked))
    (repo / "plain").mkdir()
    assert gitwt.is_linked_worktree(linked)
    assert not gitwt.is_linked_worktree(repo), "The main checkout has a .git directory."
    assert not gitwt.is_linked_worktree(repo / "plain")


def test_is_locked_follows_the_lock_of_that_worktree_only(repo, tmp_path):
    locked, free = tmp_path / "locked", tmp_path / "free"
    git(repo, "worktree", "add", "-q", "--detach", str(locked))
    git(repo, "worktree", "add", "-q", "--detach", str(free))
    git(repo, "worktree", "lock", str(locked))
    assert gitwt.is_locked(repo, locked) and not gitwt.is_locked(repo, free)
    assert not gitwt.is_locked(repo, tmp_path / "unknown"), "A path git does not list was reported locked."


def test_head_of_names_the_commit_of_a_linked_worktree(repo, tmp_path):
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "-q", "--detach", str(linked))
    assert gitwt.head_of(linked) == _head(repo)


def test_head_of_a_plain_directory_inside_a_repository_is_none_not_the_outer_head(repo):
    (repo / "plain").mkdir()
    assert gitwt.head_of(repo / "plain") is None, "git answered with the HEAD of the outer repository."
    assert gitwt.head_of(repo / "missing") is None


def test_changes_lists_modified_and_untracked_files_and_is_empty_when_clean(repo):
    assert gitwt.changes(repo) == []
    write(repo, "a.txt", "two\n")
    write(repo, "b.txt", "new\n")
    assert sorted(gitwt.changes(repo)) == [" M a.txt", "?? b.txt"]


def test_changes_reads_the_status_without_refreshing_the_index(repo):
    stale_stat(repo / "a.txt")
    before = index_state(repo)
    time.sleep(0.05)
    assert gitwt.changes(repo) == []
    assert index_state(repo) == before, "changes rewrote the index to refresh its stat data."
    git(repo, "status", "--porcelain")
    assert index_state(repo) != before, "The setup left the stat data fresh, so the check above proves nothing."


def test_changes_refuses_a_directory_that_is_not_a_working_tree(tmp_path):
    (tmp_path / "plain").mkdir()
    with pytest.raises(gitwt.GitError):
        gitwt.changes(tmp_path / "plain")


def test_add_worktree_detached_checks_the_commit_out(repo, tmp_path):
    tree = tmp_path / "tree"
    gitwt.add_worktree(repo, tree, _head(repo))
    assert gitwt.is_linked_worktree(tree) and gitwt.head_of(tree) == _head(repo)
    assert [entry.branch for entry in gitwt.list_worktrees(repo) if entry.path.resolve() == tree.resolve()] == [None]


def test_add_worktree_can_check_an_existing_branch_out(repo, tmp_path):
    tree = tmp_path / "tree"
    git(repo, "branch", "wt/x")
    gitwt.add_worktree(repo, tree, "wt/x", detach=False)
    assert [entry.branch for entry in gitwt.list_worktrees(repo) if entry.path.resolve() == tree.resolve()] == ["wt/x"]


def test_create_branch_makes_the_branch_at_the_ref_and_nothing_else(repo):
    gitwt.create_branch(repo, "wt/x", _head(repo))
    assert git(repo, "rev-parse", "wt/x").strip() == _head(repo)
    assert [entry.branch for entry in gitwt.list_worktrees(repo)] == [git(repo, "branch", "--show-current").strip()]


def test_create_branch_refuses_a_branch_that_exists_and_leaves_it_where_it_was(repo):
    git(repo, "branch", "taken")
    git(repo, "commit", "-q", "--allow-empty", "-m", "later")
    before = git(repo, "rev-parse", "taken").strip()
    with pytest.raises(gitwt.GitError, match="taken"):
        gitwt.create_branch(repo, "taken", _head(repo))
    assert git(repo, "rev-parse", "taken").strip() == before


def test_add_worktree_replaces_a_locked_registration_whose_directory_is_gone(repo, tmp_path):
    tree = tmp_path / "tree"
    git(repo, "worktree", "add", "--no-checkout", "--lock", "--detach", "-q", str(tree), _head(repo))
    shutil.rmtree(tree)
    gitwt.add_worktree(repo, tree, _head(repo))
    assert (tree / "a.txt").is_file() and not gitwt.is_locked(repo, tree)


def test_remove_worktree_removes_the_directory_and_its_registration_only(repo, tmp_path):
    ghost, tree = tmp_path / "ghost", tmp_path / "tree"
    git(repo, "worktree", "add", "-q", "--detach", str(ghost))
    shutil.rmtree(ghost)
    gitwt.add_worktree(repo, tree, _head(repo))
    gitwt.remove_worktree(repo, tree)
    assert not tree.exists() and str(tree) not in _registered(repo)
    assert str(ghost) in _registered(repo), "A registration that was not the removed one's was dropped."


def test_remove_worktree_removes_a_locked_worktree_that_holds_changes(repo, tmp_path):
    tree = tmp_path / "tree"
    gitwt.add_worktree(repo, tree, _head(repo))
    git(repo, "worktree", "lock", str(tree))
    write(tree, "a.txt", "edited\n")
    gitwt.remove_worktree(repo, tree)
    assert not tree.exists() and str(tree) not in _registered(repo)


def test_remove_worktree_removes_a_plain_directory(repo, tmp_path):
    plain = tmp_path / "plain"
    write(plain, "x.txt", "x\n")
    gitwt.remove_worktree(repo, plain)
    assert not plain.exists()


def test_remove_worktree_raises_when_the_directory_is_still_there(repo, tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    gitwt.add_worktree(repo, tree, _head(repo))
    real_git = gitwt.run_git

    def refuse_removal(root, args, env=None, stdin=None):
        if list(args[:2]) == ["worktree", "remove"]:
            raise gitwt.GitError("refused")
        return real_git(root, args, env, stdin)

    monkeypatch.setattr(gitwt, "run_git", refuse_removal)
    monkeypatch.setattr(gitwt, "shutil", types.SimpleNamespace(rmtree=lambda *args, **kwargs: None))
    with pytest.raises(gitwt.GitError, match="could not be removed"):
        gitwt.remove_worktree(repo, tree)


def test_gitwt_never_runs_git_worktree_prune():
    source = ast.parse(Path(gitwt.__file__).read_text())
    strings = [
        node.value for node in ast.walk(source) if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert "prune" not in strings, "gitwt passes prune to git, which deregisters worktrees of other machines."
    names = [node.name for node in ast.walk(source) if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    assert not [name for name in names if "prune" in name], f"gitwt defines a prune: {names!r}."


def test_no_gitwt_function_passes_prune_to_git(repo, tmp_path, monkeypatch):
    seen = []
    real_git = gitwt.run_git
    real_result = gitwt.git_result

    def spy(root, args, env=None, stdin=None):
        seen.append(list(args))
        return real_git(root, args, env, stdin)

    def spy_result(root, args, env=None, stdin=None):
        seen.append(list(args))
        return real_result(root, args, env, stdin)

    monkeypatch.setattr(gitwt, "run_git", spy)
    monkeypatch.setattr(gitwt, "git_result", spy_result)
    tree = tmp_path / "tree"
    head = _head(repo)
    gitwt.create_branch(repo, "wt/y", head)
    gitwt.add_worktree(repo, tree, "wt/y", detach=False)
    gitwt.list_worktrees(repo)
    gitwt.main_checkout(tree)
    gitwt.is_locked(repo, tree)
    gitwt.head_of(tree)
    gitwt.changes(tree)
    gitwt.git_result(tree, ["status"])
    gitwt.is_ancestor(repo, "wt/y", "HEAD")
    gitwt.for_each_ref_containing(repo, "refs/heads", [head])
    gitwt.create_branch(tree, "wt/done", "HEAD")
    gitwt.delete_branch(tree, "wt/done")
    _topic(tree, "wt/topic", {"a.txt": "theirs\n"})
    write(tree, "a.txt", "ours\n")
    git(tree, "commit", "-q", "-am", "ours")
    gitwt.merge_conflicts(tree, "HEAD", "wt/topic")
    with pytest.raises(gitwt.GitError):
        gitwt.merge_no_ff(tree, "wt/topic", "Merge wt/topic")
    gitwt.abort_merge(tree)
    gitwt.delete_branch(tree, "wt/topic", force=True)
    gitwt.remove_worktree(repo, tree)
    assert seen and not [args for args in seen if "prune" in args], f"A call passed prune: {seen!r}."
    # Every function must have been driven, so each must have produced its own exact argument list.
    required = {
        "add_worktree": ["worktree", "add", "-f", "-f", "-q", str(tree), "wt/y"],
        "list_worktrees": ["worktree", "list", "--porcelain"],
        "head_of": ["rev-parse", "HEAD"],
        "changes": ["--no-optional-locks", "status", "--porcelain"],
        "create_branch": ["branch", "--end-of-options", "wt/y", head],
        "is_ancestor": ["merge-base", "--is-ancestor", "--end-of-options", "wt/y", "HEAD"],
        "for_each_ref_containing": ["for-each-ref", "--format=%(refname)", f"--contains={head}", "refs/heads"],
        "merge_conflicts": ["merge-tree", "--write-tree", "--name-only", "-z", "--end-of-options", "HEAD", "wt/topic"],
        "merge_no_ff": ["merge", "--no-ff", "-m", "Merge wt/topic", "--end-of-options", "wt/topic"],
        "abort_merge": ["merge", "--abort"],
        "delete_branch": ["branch", "-d", "--end-of-options", "wt/done"],
        "delete_branch force": ["branch", "-D", "--end-of-options", "wt/topic"],
        "remove_worktree": ["worktree", "remove", "-f", "-f", str(tree)],
    }
    for name, args in required.items():
        assert args in seen, f"{name} never ran {args!r}, so the test did not drive it. Saw {seen!r}."


def _here(repo: Path) -> str:
    return git(repo, "branch", "--show-current").strip()


def _topic(repo: Path, branch: str, edits: dict[str, str]) -> str:
    """Create `branch` at HEAD with one commit holding `edits`, leave HEAD where it was and return the new commit."""
    here = _here(repo)
    git(repo, "switch", "-q", "-c", branch)
    for rel, text in edits.items():
        write(repo, rel, text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", f"{branch} edit")
    sha = _head(repo)
    git(repo, "switch", "-q", here)
    return sha


def _commit(repo: Path, edits: dict[str, str], message: str = "edit") -> str:
    for rel, text in edits.items():
        write(repo, rel, text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return _head(repo)


def _snapshot(repo: Path) -> tuple:
    files = sorted(
        (str(p.relative_to(repo)), p.read_bytes()) for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts
    )
    return (
        _head(repo),
        git(repo, "status", "--porcelain"),
        git(repo, "for-each-ref"),
        git(repo, "branch", "--show-current"),
        files,
    )


def test_is_ancestor_is_true_for_a_parent_a_commit_itself_and_false_for_the_reverse(repo):
    base = _head(repo)
    child = _commit(repo, {"a.txt": "two\n"})
    assert gitwt.is_ancestor(repo, base, child)
    assert not gitwt.is_ancestor(repo, child, base)
    assert gitwt.is_ancestor(repo, child, child)


def test_is_ancestor_raises_for_an_unknown_ref_instead_of_answering_false(repo):
    with pytest.raises(gitwt.GitError, match="is-ancestor"):
        gitwt.is_ancestor(repo, "no-such-ref", "HEAD")
    with pytest.raises(gitwt.GitError, match="is-ancestor"):
        gitwt.is_ancestor(repo, "HEAD", "no-such-ref")


def test_merge_conflicts_is_empty_for_branches_that_touch_different_files(repo):
    _topic(repo, "topic", {"b.txt": "theirs\n"})
    _commit(repo, {"c.txt": "ours\n"})
    assert gitwt.merge_conflicts(repo, _here(repo), "topic") == []


def test_merge_conflicts_names_the_file_both_branches_edited_on_the_same_line(repo):
    _topic(repo, "topic", {"a.txt": "theirs\n"})
    _commit(repo, {"a.txt": "ours\n"})
    assert gitwt.merge_conflicts(repo, _here(repo), "topic") == ["a.txt"]


def test_merge_conflicts_names_every_conflicted_file(repo):
    _commit(repo, {"b.txt": "base\n", "dir/c.txt": "base\n"}, "more files")
    _topic(repo, "topic", {"a.txt": "theirs\n", "b.txt": "theirs\n", "dir/c.txt": "theirs\n"})
    _commit(repo, {"a.txt": "ours\n", "b.txt": "ours\n"})
    assert gitwt.merge_conflicts(repo, _here(repo), "topic") == ["a.txt", "b.txt"]
    _commit(repo, {"dir/c.txt": "ours\n"})
    assert gitwt.merge_conflicts(repo, _here(repo), "topic") == ["a.txt", "b.txt", "dir/c.txt"]


def test_merge_conflicts_returns_paths_raw_that_git_would_quote(repo):
    names = ["a.txt", "back\\slash.txt", 'q"t.txt', "tab\tfile.txt", "x\ny.txt"]
    _commit(repo, {name: "base\n" for name in names}, "many files")
    _topic(repo, "topic", {name: "theirs\n" for name in names})
    _commit(repo, {name: "ours\n" for name in names})
    assert gitwt.merge_conflicts(repo, _here(repo), "topic") == names


def test_merge_conflicts_names_a_file_with_a_newline_next_to_a_plain_one_and_nothing_else(repo):
    _commit(repo, {"x\ny.txt": "base\n"}, "newline file")
    _topic(repo, "topic", {"a.txt": "theirs\n", "x\ny.txt": "theirs\n"})
    _commit(repo, {"a.txt": "ours\n", "x\ny.txt": "ours\n"})
    assert gitwt.merge_conflicts(repo, _here(repo), "topic") == ["a.txt", "x\ny.txt"]


def test_merge_conflicts_returns_a_path_that_is_not_utf8_as_surrogate_escapes(repo):
    name = os.fsdecode(b"odd-\xff.txt")
    try:
        _commit(repo, {name: "base\n"}, "odd file")
    except OSError:
        pytest.skip("The filesystem refuses a file name that is not UTF-8.")
    _topic(repo, "topic", {name: "theirs\n"})
    _commit(repo, {name: "ours\n"})
    assert gitwt.merge_conflicts(repo, _here(repo), "topic") == [name]


@pytest.mark.parametrize(
    "stdout",
    ["a" * 40 + "\0", "a" * 40 + "\0\0" + "1\0a.txt\0CONFLICT (contents)\0CONFLICT (content): in a.txt\n\0"],
    ids=["tree-only", "tree-and-messages"],
)
def test_merge_conflicts_raises_when_git_exits_1_with_a_tree_id_and_no_path(monkeypatch, tmp_path, stdout):
    monkeypatch.setattr(gitwt, "git_result", lambda root, args, env=None, stdin=None: (1, stdout, ""))
    with pytest.raises(gitwt.GitError, match="could not be judged"):
        gitwt.merge_conflicts(tmp_path, "HEAD", "topic")


def test_merge_conflicts_still_reads_exit_0_with_a_tree_id_as_clean(monkeypatch, tmp_path):
    monkeypatch.setattr(gitwt, "git_result", lambda root, args, env=None, stdin=None: (0, "a" * 40 + "\0", ""))
    assert gitwt.merge_conflicts(tmp_path, "HEAD", "topic") == []


def test_merge_conflicts_changes_no_ref_no_file_and_no_status(repo):
    _topic(repo, "topic", {"a.txt": "theirs\n"})
    _commit(repo, {"a.txt": "ours\n"})
    write(repo, "scratch.txt", "untracked\n")
    before = _snapshot(repo)
    assert gitwt.merge_conflicts(repo, _here(repo), "topic") == ["a.txt"]
    assert _snapshot(repo) == before, "Probing the merge changed the repository."
    assert not (repo / ".git" / "MERGE_HEAD").exists()


def test_merge_conflicts_raises_for_unrelated_histories_and_unknown_refs(repo):
    here = _here(repo)
    git(repo, "switch", "-q", "--orphan", "other")
    _commit(repo, {"o.txt": "orphan\n"}, "orphan")
    git(repo, "switch", "-q", here)
    with pytest.raises(gitwt.GitError, match="merge-tree"):
        gitwt.merge_conflicts(repo, here, "other")
    with pytest.raises(gitwt.GitError, match="merge-tree"):
        gitwt.merge_conflicts(repo, here, "no-such-ref")


def test_merge_no_ff_makes_a_merge_commit_even_when_a_fast_forward_is_possible(repo):
    base = _head(repo)
    topic = _topic(repo, "topic", {"b.txt": "theirs\n"})
    gitwt.merge_no_ff(repo, "topic", "Merge topic")
    assert git(repo, "rev-list", "--parents", "-n", "1", "HEAD").split()[1:] == [base, topic]
    assert git(repo, "log", "-1", "--format=%s").strip() == "Merge topic"
    assert (repo / "b.txt").read_text() == "theirs\n"


def test_merge_no_ff_on_a_conflict_raises_and_leaves_the_merge_in_progress(repo):
    _topic(repo, "topic", {"a.txt": "theirs\n"})
    ours = _commit(repo, {"a.txt": "ours\n"})
    with pytest.raises(gitwt.GitError, match="merge"):
        gitwt.merge_no_ff(repo, "topic", "Merge topic")
    assert (repo / ".git" / "MERGE_HEAD").is_file(), "The merge was not left in progress."
    assert _head(repo) == ours


def test_abort_merge_restores_the_head_and_a_clean_tree_after_a_conflict(repo):
    _topic(repo, "topic", {"a.txt": "theirs\n"})
    ours = _commit(repo, {"a.txt": "ours\n"})
    with pytest.raises(gitwt.GitError):
        gitwt.merge_no_ff(repo, "topic", "Merge topic")
    assert git(repo, "status", "--porcelain").strip(), "The conflict left the tree clean."
    gitwt.abort_merge(repo)
    assert git(repo, "status", "--porcelain") == ""
    assert _head(repo) == ours and not (repo / ".git" / "MERGE_HEAD").exists()
    assert (repo / "a.txt").read_text() == "ours\n"


def test_abort_merge_without_a_merge_in_progress_raises(repo):
    with pytest.raises(gitwt.GitError, match="merge"):
        gitwt.abort_merge(repo)


def test_delete_branch_removes_a_merged_branch_and_refuses_an_unmerged_one(repo):
    _topic(repo, "merged", {"b.txt": "x\n"})
    gitwt.merge_no_ff(repo, "merged", "Merge merged")
    gitwt.delete_branch(repo, "merged")
    assert git(repo, "branch", "--list", "merged").strip() == ""
    unmerged = _topic(repo, "unmerged", {"c.txt": "y\n"})
    with pytest.raises(gitwt.GitError, match="unmerged"):
        gitwt.delete_branch(repo, "unmerged")
    assert git(repo, "rev-parse", "unmerged").strip() == unmerged, "The refused branch moved or vanished."
    gitwt.delete_branch(repo, "unmerged", force=True)
    assert git(repo, "branch", "--list", "unmerged").strip() == ""


def test_delete_branch_judges_merged_against_the_head_of_the_directory_it_is_given(repo, tmp_path):
    dev = tmp_path / "dev"
    gitwt.create_branch(repo, "dev", _head(repo))
    gitwt.add_worktree(repo, dev, "dev", detach=False)
    _topic(dev, "topic", {"b.txt": "x\n"})
    gitwt.merge_no_ff(dev, "topic", "Merge topic")
    with pytest.raises(gitwt.GitError, match="not fully merged"):
        gitwt.delete_branch(repo, "topic")
    assert git(repo, "branch", "--list", "topic").strip(), "The refused deletion removed the branch."
    gitwt.delete_branch(dev, "topic")
    assert git(repo, "branch", "--list", "topic").strip() == ""


def _raw_branch(repo: Path, name: str, commit: str) -> None:
    """Point the branch `name` at `commit` with `update-ref`, which takes names that `git branch` refuses."""
    git(repo, "update-ref", f"refs/heads/{name}", commit)


OPTION_LIKE = ["--abort", "-x"]


@pytest.mark.parametrize("name", OPTION_LIKE)
def test_merge_no_ff_takes_a_branch_named_like_an_option_as_a_branch(repo, name):
    _raw_branch(repo, name, _topic(repo, "topic", {"b.txt": "theirs\n"}))
    gitwt.merge_no_ff(repo, name, "Merge the dash branch")
    assert git(repo, "log", "-1", "--format=%s").strip() == "Merge the dash branch"
    assert (repo / "b.txt").read_text() == "theirs\n"


@pytest.mark.parametrize("name", OPTION_LIKE)
def test_delete_branch_takes_a_branch_named_like_an_option_as_a_branch(repo, name):
    _raw_branch(repo, name, _head(repo))
    _raw_branch(repo, "keep", _head(repo))
    gitwt.delete_branch(repo, name)
    assert git(repo, "for-each-ref", "--format=%(refname)", "refs/heads/-*").strip() == ""
    _raw_branch(repo, name, _head(repo))
    gitwt.delete_branch(repo, name, force=True)
    assert git(repo, "for-each-ref", "--format=%(refname)", "refs/heads/-*").strip() == ""
    assert git(repo, "branch", "--list", "keep").strip(), "A branch that was not named was deleted."


@pytest.mark.parametrize("name", OPTION_LIKE)
def test_is_ancestor_takes_a_branch_named_like_an_option_as_a_branch(repo, name):
    base = _head(repo)
    _raw_branch(repo, name, _commit(repo, {"a.txt": "two\n"}))
    assert gitwt.is_ancestor(repo, base, name)
    assert gitwt.is_ancestor(repo, name, "HEAD")
    assert not gitwt.is_ancestor(repo, name, base)


@pytest.mark.parametrize("name", OPTION_LIKE)
def test_merge_conflicts_takes_a_branch_named_like_an_option_as_a_branch(repo, name):
    _raw_branch(repo, name, _topic(repo, "topic", {"a.txt": "theirs\n"}))
    ours = _commit(repo, {"a.txt": "ours\n"})
    assert gitwt.merge_conflicts(repo, ours, name) == ["a.txt"]
    assert gitwt.merge_conflicts(repo, name, ours) == ["a.txt"]
    assert gitwt.merge_conflicts(repo, name, "topic") == []


@pytest.mark.parametrize("name", OPTION_LIKE)
def test_create_branch_starts_at_a_branch_named_like_an_option(repo, name):
    tip = _topic(repo, "topic", {"b.txt": "theirs\n"})
    _raw_branch(repo, name, tip)
    gitwt.create_branch(repo, "made", name)
    assert git(repo, "rev-parse", "made").strip() == tip


@pytest.mark.parametrize("name", OPTION_LIKE)
def test_create_branch_refuses_a_new_name_that_looks_like_an_option_as_a_name(repo, name):
    with pytest.raises(gitwt.GitError, match="not a valid branch name"):
        gitwt.create_branch(repo, name, _head(repo))
    assert git(repo, "for-each-ref", "--format=%(refname)", "refs/heads/-*").strip() == ""


def test_for_each_ref_containing_lists_the_refs_under_the_prefix_that_hold_a_commit(repo):
    base = _head(repo)
    left = _topic(repo, "left", {"l.txt": "l\n"})
    right = _topic(repo, "right", {"r.txt": "r\n"})
    git(repo, "update-ref", "refs/simrl/code/z", right)
    git(repo, "update-ref", "refs/simrl/code/b", left)
    git(repo, "update-ref", "refs/simrl/code/a", base)
    git(repo, "update-ref", "refs/other/c", left)
    assert gitwt.for_each_ref_containing(repo, "refs/simrl/code", [left]) == ["refs/simrl/code/b"]
    assert gitwt.for_each_ref_containing(repo, "refs/simrl/code", [left, right]) == [
        "refs/simrl/code/b",
        "refs/simrl/code/z",
    ]
    assert gitwt.for_each_ref_containing(repo, "refs/simrl/code", [base]) == [
        "refs/simrl/code/a",
        "refs/simrl/code/b",
        "refs/simrl/code/z",
    ]


def test_for_each_ref_containing_lists_nothing_for_no_commits(repo):
    git(repo, "update-ref", "refs/simrl/code/a", _head(repo))
    assert gitwt.for_each_ref_containing(repo, "refs/simrl/code", []) == []


def _odd_file(repo: Path, tail: bytes = b"") -> str:
    """Create an untracked file whose name holds the byte 0xff in `repo` and return the name as Python reads it."""
    name = b"odd-\xff" + tail
    try:
        with open(os.fsencode(repo) + b"/" + name, "wb") as handle:
            handle.write(b"x\n")
    except OSError:
        pytest.skip("The filesystem refuses a file name that is not UTF-8.")
    return os.fsdecode(name)


def test_run_git_returns_a_file_name_that_is_not_utf8_unharmed(repo):
    name = _odd_file(repo)
    listed = gitwt.run_git(repo, ["ls-files", "-z", "--others"]).split("\0")
    assert name in listed, f"The name did not survive the pipe: {listed!r}."


def test_run_git_sends_a_file_name_that_is_not_utf8_through_stdin(repo):
    name = _odd_file(repo)
    gitwt.run_git(repo, ["add", "--pathspec-from-file=-", "--pathspec-file-nul"], stdin=name + "\0")
    assert name in gitwt.run_git(repo, ["ls-files", "-z"]).split("\0"), "The name sent on stdin was not the file."


def test_run_git_in_a_directory_that_is_missing_raises_git_error(tmp_path):
    with pytest.raises(gitwt.GitError, match="could not run"):
        gitwt.run_git(tmp_path / "missing", ["status"])


def test_a_bare_repository_is_listed_as_bare_and_has_no_main_checkout(tmp_path):
    bare = tmp_path / "bare.git"
    git(tmp_path, "init", "-q", "--bare", str(bare))
    listed = gitwt.list_worktrees(bare)
    assert [(entry.path.resolve(), entry.bare) for entry in listed] == [(bare.resolve(), True)]
    with pytest.raises(gitwt.GitError, match="bare repository"):
        gitwt.main_checkout(bare)


def test_a_worktree_whose_directory_is_gone_is_listed_as_prunable_and_the_others_are_not(repo, tmp_path):
    gone, kept = tmp_path / "gone", tmp_path / "kept"
    git(repo, "worktree", "add", "-q", "--detach", str(gone))
    git(repo, "worktree", "add", "-q", "--detach", str(kept))
    shutil.rmtree(gone)
    by_path = {entry.path.resolve(): entry for entry in gitwt.list_worktrees(repo)}
    assert by_path[gone.resolve()].prunable is not None, "A worktree with no directory was not reported."
    assert by_path[kept.resolve()].prunable is None and by_path[repo.resolve()].prunable is None
    assert str(gone) in _registered(repo), "Listing a prunable worktree dropped its registration."


def test_a_prunable_line_gives_its_reason_or_an_empty_string(monkeypatch, tmp_path):
    listing = (
        f"worktree {tmp_path}\nHEAD abc\nbranch refs/heads/main\n\n"
        f"worktree {tmp_path}/x\nHEAD abc\ndetached\nprunable\n\n"
        f"worktree {tmp_path}/y\nHEAD abc\ndetached\nprunable gitdir file points to non-existent location\n"
    )
    monkeypatch.setattr(gitwt, "run_git", lambda root, args, env=None, stdin=None: listing)
    listed = gitwt.list_worktrees(tmp_path)
    assert [entry.prunable for entry in listed] == [None, "", "gitdir file points to non-existent location"]
    assert [entry.bare for entry in listed] == [False, False, False]


def test_remove_worktree_raises_for_a_broken_symlink_and_leaves_the_link(repo, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "nowhere")
    with pytest.raises(gitwt.GitError, match="could not be removed"):
        gitwt.remove_worktree(repo, link)
    assert link.is_symlink(), "The link was deleted."


def test_remove_worktree_refuses_a_symlink_to_another_worktree_and_leaves_that_worktree(repo, tmp_path):
    target, link = tmp_path / "target", tmp_path / "link"
    gitwt.add_worktree(repo, target, _head(repo))
    write(target, "outputs/result.jsonl", "kept\n")
    link.symlink_to(target)
    with pytest.raises(gitwt.GitError, match="symlink"):
        gitwt.remove_worktree(repo, link)
    assert link.is_symlink(), "The link was deleted."
    assert (target / "outputs" / "result.jsonl").read_text() == "kept\n", "The target worktree lost its files."
    assert str(target) in _registered(repo), "The target worktree lost its registration."
