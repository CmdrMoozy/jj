// Copyright 2023-2025 The Jujutsu Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Merge trees by recursing into entries (subtrees, files)

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::collections::HashSet;
use std::future::ready;
use std::hash::Hash;
use std::hash::Hasher;
use std::iter::zip;
use std::ptr;
use std::sync::Arc;
use std::vec;

use futures::AsyncReadExt as _;
use futures::FutureExt as _;
use futures::future::poll_fn;
use futures::future::try_join_all;
use itertools::Itertools as _;

use crate::backend;
use crate::backend::BackendError;
use crate::backend::BackendResult;
use crate::backend::MergedTreeVal;
use crate::backend::MergedTreeValue;
use crate::backend::TreeId;
use crate::backend::TreeValue;
use crate::files;
use crate::filtered_tree_writer::write_filtered_tree;
use crate::matchers::Matcher;
use crate::matchers::Visit;
use crate::merge::Merge;
use crate::merge::MergeBuilder;
use crate::merge::SameChange;
use crate::merged_tree::all_merged_tree_entries;
use crate::object_id::ObjectId as _;
use crate::repo_path::RepoPath;
use crate::repo_path::RepoPathBuf;
use crate::repo_path::RepoPathComponentBuf;
use crate::store::Store;
use crate::tree::Tree;
use crate::tree_walk::PrioritizedFutures;

/// The returned conflict will either be resolved or have the same number of
/// sides as the input.
pub async fn merge_trees(store: &Arc<Store>, merge: Merge<TreeId>) -> BackendResult<Merge<TreeId>> {
    merge_filtered_trees(store, merge.into_map(|tree_id| (tree_id, None))).await
}

/// A matcher that a term of a merge of trees is filtered by. The term then has
/// only the files that match, as a tree written by `MergedTree::filtered()`
/// does.
///
/// Two filters are equal if they are the same matcher object. Trees that are
/// equal then stay equal when filtered, so the merge can tell that without
/// reading them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TreeFilter<'a>(pub &'a dyn Matcher);

impl PartialEq for TreeFilter<'_> {
    fn eq(&self, other: &Self) -> bool {
        // The vtables are compared as well, because another matcher can be at the
        // same address, such as the first field of this one, or another one of
        // zero size. Matchers with the same vtable at the same address match the
        // same files. Vtables can be duplicated, so a matcher may not be equal to
        // itself. That only means that more trees are read.
        ptr::eq(self.0, other.0)
    }
}

impl Eq for TreeFilter<'_> {}

impl Hash for TreeFilter<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        ptr::from_ref(self.0).cast::<()>().hash(state);
    }
}

/// A tree to merge, and the filter to apply to it, if any.
pub(crate) type FilteredTreeId<'a> = (TreeId, Option<TreeFilter<'a>>);

/// The value of a term at a path, and the filter that's still to be applied to
/// it, if any. Only a tree has a filter, because a file is either in the
/// filtered term or it isn't.
type TermValue<'a, V = TreeValue> = (V, Option<TreeFilter<'a>>);

/// Like `merge_trees()`, but the trees that have a filter are filtered by it
/// first. The filtered trees are not written to the backend, and their
/// directories are only read where the merge needs them.
pub(crate) async fn merge_filtered_trees(
    store: &Arc<Store>,
    merge: Merge<FilteredTreeId<'_>>,
) -> BackendResult<Merge<TreeId>> {
    let merge = match merge.into_resolved() {
        Ok((tree_id, None)) => return Ok(Merge::resolved(tree_id)),
        Ok(tree) => Merge::resolved(tree),
        Err(merge) => merge,
    };

    let mut merger = TreeMerger {
        store: store.clone(),
        trees_to_resolve: BTreeMap::new(),
        work: PrioritizedFutures::new(store.concurrency()),
    };
    merger.enqueue_tree_read(RepoPathBuf::root(), merge.into_map(Some));
    let trees = merger.merge().await?;
    Ok(trees.map(|tree| tree.id().clone()))
}

/// Returns the value a term has at `path`, given that its tree has `value`
/// there and that `filter` is applied to the tree.
fn filter_value<'a, 'v>(
    path: &RepoPath,
    value: &'v TreeValue,
    filter: Option<TreeFilter<'a>>,
) -> Option<TermValue<'a, &'v TreeValue>> {
    let Some(TreeFilter(matcher)) = filter else {
        return Some((value, None));
    };
    if matches!(value, TreeValue::Tree(_)) {
        let visit = matcher.visit(path);
        if visit.is_nothing() {
            None
        } else if visit == Visit::AllRecursively {
            Some((value, None))
        } else {
            Some((value, filter))
        }
    } else {
        matcher.matches(path).then_some((value, None))
    }
}

/// If `values` is a merge of trees, returns the trees. As for
/// [`MergedTreeValueExt::is_tree()`](crate::backend::MergedTreeValueExt::is_tree),
/// terms that aren't trees don't count if they cancel out.
fn to_tree_merge<'a>(
    values: &Merge<Option<TermValue<'a>>>,
) -> Option<Merge<Option<FilteredTreeId<'a>>>> {
    let convert_term = |term: &Option<TermValue<'a>>| match term {
        None => Ok(None),
        Some((TreeValue::Tree(tree_id), filter)) => Ok(Some((tree_id.clone(), *filter))),
        Some(_) => Err(()),
    };
    if let Ok(trees) = values.try_map(convert_term) {
        return Some(trees);
    }
    let has_tree = |term: &Option<TermValue<'a>>| matches!(term, Some((TreeValue::Tree(_), _)));
    if !values.iter().any(has_tree) {
        return None;
    }
    values
        .clone()
        .replace_canceled_terms(None)
        .try_map(convert_term)
        .ok()
}

struct MergedTreeInput {
    /// The trees that are merged.
    trees: Merge<Tree>,
    resolved: BTreeMap<RepoPathComponentBuf, TreeValue>,
    /// Entries that we're currently waiting for data for in order to resolve
    /// them. When this set becomes empty, we're ready to write the tree(s).
    pending_lookup: HashSet<RepoPathComponentBuf>,
    conflicts: BTreeMap<RepoPathComponentBuf, MergedTreeValue>,
}

impl MergedTreeInput {
    fn new(trees: Merge<Tree>, resolved: BTreeMap<RepoPathComponentBuf, TreeValue>) -> Self {
        Self {
            trees,
            resolved,
            pending_lookup: HashSet::new(),
            conflicts: BTreeMap::new(),
        }
    }

    fn mark_completed(
        &mut self,
        basename: RepoPathComponentBuf,
        value: MergedTreeValue,
        same_change: SameChange,
    ) {
        let was_pending = self.pending_lookup.remove(&basename);
        assert!(was_pending, "No pending lookup for {basename:?}");
        if let Some(resolved) = value.resolve_trivial(same_change) {
            if let Some(resolved) = resolved.as_ref() {
                self.resolved.insert(basename, resolved.clone());
            }
        } else {
            self.conflicts.insert(basename, value);
        }
    }

    fn into_backend_trees(self) -> Merge<backend::Tree> {
        assert!(self.pending_lookup.is_empty());

        fn by_name(
            (name1, _): &(RepoPathComponentBuf, TreeValue),
            (name2, _): &(RepoPathComponentBuf, TreeValue),
        ) -> bool {
            name1 < name2
        }

        if self.conflicts.is_empty() {
            let all_entries = self.resolved.into_iter().collect();
            Merge::resolved(backend::Tree::from_sorted_entries(all_entries))
        } else {
            // Create a Merge with the conflict entries for each side.
            let mut conflict_entries = self.conflicts.first_key_value().unwrap().1.map(|_| vec![]);
            for (basename, value) in self.conflicts {
                assert_eq!(value.num_sides(), conflict_entries.num_sides());
                for (entries, value) in zip(&mut conflict_entries, value) {
                    if let Some(value) = value {
                        entries.push((basename.clone(), value));
                    }
                }
            }

            let mut backend_trees = vec![];
            for entries in conflict_entries {
                let backend_tree = backend::Tree::from_sorted_entries(
                    self.resolved
                        .iter()
                        .map(|(name, value)| (name.clone(), value.clone()))
                        .merge_by(entries, by_name)
                        .collect(),
                );
                backend_trees.push(backend_tree);
            }
            Merge::from_vec(backend_trees)
        }
    }
}

/// The result from an asynchronously scheduled work item.
enum TreeMergerWorkOutput<'a> {
    /// Trees that have been read (i.e. `Read` is past tense), and the filter
    /// to apply to each of them
    ReadTrees {
        dir: RepoPathBuf,
        filters: Merge<Option<TreeFilter<'a>>>,
        result: BackendResult<Merge<Tree>>,
    },
    WrittenTrees {
        dir: RepoPathBuf,
        result: BackendResult<Merge<Tree>>,
    },
    MergedFiles {
        path: RepoPathBuf,
        result: BackendResult<MergedTreeValue>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TreeMergeWorkItemKey {
    // `WriteTrees` variant first because writing trees usually results in saving memory (each
    // tree gets replaced by a `TreeValue::Tree`).
    WriteTrees { dir: RepoPathBuf },
    // `MergeFiles` variant before `ReadTrees` so files are polled before trees because they
    // typically take longer to process.
    MergeFiles { path: RepoPathBuf },
    ReadTrees { dir: RepoPathBuf },
}

struct TreeMerger<'a> {
    store: Arc<Store>,
    // Trees we're currently working on.
    trees_to_resolve: BTreeMap<RepoPathBuf, MergedTreeInput>,
    // Reads, writes, and file merges, polled up to the backend's concurrency limit.
    work: PrioritizedFutures<'a, TreeMergeWorkItemKey, TreeMergerWorkOutput<'a>>,
}

impl<'a> TreeMerger<'a> {
    async fn merge(mut self) -> BackendResult<Merge<Tree>> {
        while let Some((_key, work_item)) = poll_fn(|cx| self.work.poll_next(cx)).await {
            match work_item {
                TreeMergerWorkOutput::ReadTrees {
                    dir,
                    filters,
                    result,
                } => {
                    let tree = result?;
                    self.process_tree(dir, tree, &filters);
                }
                TreeMergerWorkOutput::WrittenTrees { dir, result } => {
                    let tree = result?;
                    if dir.is_root() {
                        assert!(self.trees_to_resolve.is_empty());
                        assert!(self.work.is_empty());
                        return Ok(tree);
                    }
                    // Propagate the write to the parent tree, replacing empty trees by `None`.
                    let new_value = tree.map(|tree| {
                        (tree.id() != self.store.empty_tree_id())
                            .then(|| TreeValue::Tree(tree.id().clone()))
                    });
                    self.mark_completed(&dir, new_value);
                }
                TreeMergerWorkOutput::MergedFiles { path, result } => {
                    let value = result?;
                    self.mark_completed(&path, value);
                }
            }
        }

        unreachable!("There was no work item for writing the root tree");
    }

    fn process_tree(
        &mut self,
        dir: RepoPathBuf,
        tree: Merge<Tree>,
        filters: &Merge<Option<TreeFilter<'a>>>,
    ) {
        // First resolve trivial merges (those that we don't need to load any more data
        // for)
        let same_change = self.store.merge_options().same_change;
        let has_filter = filters.iter().any(Option::is_some);
        let mut resolved = vec![];
        let mut non_trivial = vec![];
        for (basename, path_merge) in all_merged_tree_entries(&tree) {
            if !has_filter {
                if let Some(value) = path_merge.resolve_trivial(same_change) {
                    if let Some(value) = value.cloned() {
                        resolved.push((basename.to_owned(), value));
                    }
                } else {
                    let values = path_merge.map(|value| value.cloned().map(|value| (value, None)));
                    non_trivial.push((basename.to_owned(), values));
                }
                continue;
            }
            let path = dir.join(basename);
            let values: MergeBuilder<_> = zip(path_merge, filters)
                .map(|(value, filter)| filter_value(&path, value?, *filter))
                .collect();
            let values = values.build();
            match values.resolve_trivial(same_change) {
                Some(None) => {}
                Some(&Some((value, None))) => resolved.push((basename.to_owned(), value.clone())),
                // The filtered tree is the result, so only that tree needs to be read.
                Some(&Some((value, filter))) => {
                    let values = Merge::normal((value.clone(), filter));
                    non_trivial.push((basename.to_owned(), values));
                }
                None => {
                    let to_owned =
                        |&(value, filter): &TermValue<'a, &TreeValue>| (value.clone(), filter);
                    let values = values.map(|term| term.as_ref().map(to_owned));
                    non_trivial.push((basename.to_owned(), values));
                }
            }
        }

        // If there are no non-trivial merges, we can write the tree now.
        if non_trivial.is_empty() {
            let backend_trees = Merge::resolved(backend::Tree::from_sorted_entries(resolved));
            self.enqueue_tree_write(dir, &tree, backend_trees);
            return;
        }

        let mut unmerged_tree = MergedTreeInput::new(tree, resolved.into_iter().collect());
        for (basename, value) in non_trivial {
            let path = dir.join(&basename);
            unmerged_tree.pending_lookup.insert(basename);
            if let Some(trees) = to_tree_merge(&value) {
                self.enqueue_tree_read(path, trees);
            } else {
                // TODO: If it's e.g. a dir/file conflict, there's no need to try to
                // resolve it as a file. We should mark them to
                // `unmerged_tree.conflicts` instead.
                self.enqueue_file_merge(path, value);
            }
        }

        self.trees_to_resolve.insert(dir, unmerged_tree);
    }

    fn enqueue_tree_read(&mut self, dir: RepoPathBuf, trees: Merge<Option<FilteredTreeId<'a>>>) {
        let key = TreeMergeWorkItemKey::ReadTrees { dir: dir.clone() };
        let (tree_ids, filters) = trees
            .into_map(|tree| match tree {
                Some((tree_id, filter)) => (Some(tree_id), filter),
                None => (None, None),
            })
            .unzip();
        let work_fut = read_trees(self.store.clone(), dir.clone(), tree_ids).map(|result| {
            TreeMergerWorkOutput::ReadTrees {
                dir,
                filters,
                result,
            }
        });
        self.work.push(key, work_fut);
    }

    /// Schedules writing the result of merging `trees`.
    fn enqueue_tree_write(
        &mut self,
        dir: RepoPathBuf,
        trees: &Merge<Tree>,
        backend_trees: Merge<backend::Tree>,
    ) {
        let key = TreeMergeWorkItemKey::WriteTrees { dir: dir.clone() };
        // If the result is the same as one of the merged trees, there's nothing to
        // write.
        if let Some(backend_tree) = backend_trees.as_resolved()
            && let Some(tree) = trees.iter().find(|tree| tree.data() == backend_tree)
        {
            let result = Ok(Merge::resolved(tree.clone()));
            let output = TreeMergerWorkOutput::WrittenTrees { dir, result };
            self.work.push(key, ready(output));
            return;
        }
        let work_fut = write_trees(self.store.clone(), dir.clone(), backend_trees)
            .map(|result| TreeMergerWorkOutput::WrittenTrees { dir, result });
        self.work.push(key, work_fut);
    }

    fn enqueue_file_merge(&mut self, path: RepoPathBuf, value: Merge<Option<TermValue<'a>>>) {
        let key = TreeMergeWorkItemKey::MergeFiles { path: path.clone() };
        let work_fut = resolve_file_values_owned(self.store.clone(), path.clone(), value)
            .map(|result| TreeMergerWorkOutput::MergedFiles { path, result });
        self.work.push(key, work_fut);
    }

    fn mark_completed(&mut self, path: &RepoPath, value: MergedTreeValue) {
        let (dir, basename) = path.split().unwrap();
        let tree = self.trees_to_resolve.get_mut(dir).unwrap();
        let same_change = self.store.merge_options().same_change;
        tree.mark_completed(basename.to_owned(), value, same_change);
        // If all entries in this tree have been processed (either resolved or still a
        // conflict), schedule the writing of the tree(s) to the backend.
        if tree.pending_lookup.is_empty() {
            let tree = self.trees_to_resolve.remove(dir).unwrap();
            let trees = tree.trees.clone();
            self.enqueue_tree_write(dir.to_owned(), &trees, tree.into_backend_trees());
        }
    }
}

/// Reads the trees with the given IDs at `dir`, with empty trees for the
/// absent terms.
async fn read_trees(
    store: Arc<Store>,
    dir: RepoPathBuf,
    tree_ids: Merge<Option<TreeId>>,
) -> BackendResult<Merge<Tree>> {
    tree_ids
        .try_map_async(async |tree_id| match tree_id {
            Some(tree_id) => store.get_tree(dir.clone(), tree_id).await,
            None => Ok(Tree::empty(store.clone(), dir.clone())),
        })
        .await
}

async fn write_trees(
    store: Arc<Store>,
    dir: RepoPathBuf,
    backend_trees: Merge<backend::Tree>,
) -> BackendResult<Merge<Tree>> {
    // TODO: Could use `backend_trees.try_map_async()` here if it took `self` by
    // value or if `Backend::write_tree()` to an `Arc<backend::Tree>`.
    let trees = try_join_all(
        backend_trees
            .into_iter()
            .map(|backend_tree| store.write_tree(&dir, backend_tree)),
    )
    .await?;
    Ok(Merge::from_vec(trees))
}

async fn resolve_file_values_owned(
    store: Arc<Store>,
    path: RepoPathBuf,
    values: Merge<Option<TermValue<'_>>>,
) -> BackendResult<MergedTreeValue> {
    let values = write_filtered_terms(&store, &path, values).await?;
    let maybe_resolved = try_resolve_file_values(&store, &path, &values).await?;
    Ok(maybe_resolved.unwrap_or(values))
}

/// Applies the filters of the terms of `values` that have one, by writing the
/// filtered trees. A term whose filtered tree is empty becomes absent.
///
/// This is for a filtered tree that conflicts with a file. The tree is then a
/// term of the conflict, so there's no way around writing it.
async fn write_filtered_terms(
    store: &Arc<Store>,
    path: &RepoPath,
    values: Merge<Option<TermValue<'_>>>,
) -> BackendResult<MergedTreeValue> {
    let mut written: Vec<(FilteredTreeId<'_>, Option<TreeValue>)> = vec![];
    let mut new_values = MergeBuilder::default();
    for term in values {
        let new_value = match term {
            Some((TreeValue::Tree(tree_id), Some(filter))) => {
                let tree = (tree_id, Some(filter));
                if let Some((_, value)) = written.iter().find(|(written, _)| *written == tree) {
                    value.clone()
                } else {
                    // This rewrite has its own limit on concurrent requests, on top of
                    // the one of the merge that this is a work item of.
                    let new_tree_id =
                        write_filtered_tree(store, path, tree.0.clone(), filter.0).await?;
                    let value = (new_tree_id != *store.empty_tree_id())
                        .then_some(TreeValue::Tree(new_tree_id));
                    written.push((tree, value.clone()));
                    value
                }
            }
            Some((value, _)) => Some(value),
            None => None,
        };
        new_values.extend([new_value]);
    }
    Ok(new_values.build())
}

/// Tries to resolve file conflicts by merging the file contents. Treats missing
/// files as empty. If the file conflict cannot be resolved, returns the passed
/// `values` unmodified.
pub async fn resolve_file_values(
    store: &Arc<Store>,
    path: &RepoPath,
    values: MergedTreeValue,
) -> BackendResult<MergedTreeValue> {
    let same_change = store.merge_options().same_change;
    if let Some(resolved) = values.resolve_trivial(same_change) {
        return Ok(Merge::resolved(resolved.clone()));
    }

    let maybe_resolved = try_resolve_file_values(store, path, &values).await?;
    Ok(maybe_resolved.unwrap_or(values))
}

async fn try_resolve_file_values<T: Borrow<TreeValue>>(
    store: &Arc<Store>,
    path: &RepoPath,
    values: &Merge<Option<T>>,
) -> BackendResult<Option<MergedTreeValue>> {
    // The values may contain trees canceling each other (notably padded absent
    // trees), so we need to simplify them first.
    let simplified = values
        .map(|value| value.as_ref().map(Borrow::borrow))
        .simplify();
    // No fast path for simplified.is_resolved(). If it could be resolved, it would
    // have been caught by values.resolve_trivial() above.
    if let Some(resolved) = try_resolve_file_conflict(store, path, &simplified).await? {
        Ok(Some(Merge::normal(resolved)))
    } else {
        // Failed to merge the files, or the paths are not files
        Ok(None)
    }
}

/// Resolves file-level conflict by merging content hunks.
///
/// The input `conflict` is supposed to be simplified. It shouldn't contain
/// non-file values that cancel each other.
async fn try_resolve_file_conflict(
    store: &Store,
    filename: &RepoPath,
    conflict: &MergedTreeVal<'_>,
) -> BackendResult<Option<TreeValue>> {
    let options = store.merge_options();
    // If there are any non-file or any missing parts in the conflict, we can't
    // merge it. We check early so we don't waste time reading file contents if
    // we can't merge them anyway. At the same time we determine whether the
    // resulting file should be executable.
    let Ok(file_id_conflict) = conflict.try_map(|term| match term {
        Some(TreeValue::File {
            id,
            executable: _,
            copy_id: _,
        }) => Ok(id),
        _ => Err(()),
    }) else {
        return Ok(None);
    };
    let Ok(executable_conflict) = conflict.try_map(|term| match term {
        Some(TreeValue::File {
            id: _,
            executable,
            copy_id: _,
        }) => Ok(executable),
        _ => Err(()),
    }) else {
        return Ok(None);
    };
    let Ok(copy_id_conflict) = conflict.try_map(|term| match term {
        Some(TreeValue::File {
            id: _,
            executable: _,
            copy_id,
        }) => Ok(copy_id),
        _ => Err(()),
    }) else {
        return Ok(None);
    };
    // TODO: Whether to respect options.same_change to merge executable and
    // copy_id? Should also update conflicts::resolve_file_executable().
    let Some(&&executable) = executable_conflict.resolve_trivial(SameChange::Accept) else {
        // We're unable to determine whether the result should be executable
        return Ok(None);
    };
    let Some(&copy_id) = copy_id_conflict.resolve_trivial(SameChange::Accept) else {
        // We're unable to determine the file's copy ID
        return Ok(None);
    };
    if let Some(&resolved_file_id) = file_id_conflict.resolve_trivial(options.same_change) {
        // Don't bother reading the file contents if the conflict can be trivially
        // resolved.
        return Ok(Some(TreeValue::File {
            id: resolved_file_id.clone(),
            executable,
            copy_id: copy_id.clone(),
        }));
    }

    // While the input conflict should be simplified by caller, it might contain
    // terms which only differ in executable bits. Simplify the conflict further
    // for two reasons:
    // 1. Avoid reading unchanged file contents
    // 2. The simplified conflict can sometimes be resolved when the unsimplfied one
    //    cannot
    let file_id_conflict = file_id_conflict.simplify();

    let contents = file_id_conflict
        .try_map_async(async |file_id| {
            let mut content = vec![];
            let mut reader = store.read_file(filename, file_id).await?;
            reader
                .read_to_end(&mut content)
                .await
                .map_err(|err| BackendError::ReadObject {
                    object_type: file_id.object_type(),
                    hash: file_id.hex(),
                    source: err.into(),
                })?;
            BackendResult::Ok(content)
        })
        .await?;
    if let Some(merged_content) = files::try_merge(&contents, options) {
        let id = store
            .write_file(filename, &mut merged_content.as_slice())
            .await?;
        Ok(Some(TreeValue::File {
            id,
            executable,
            copy_id: copy_id.clone(),
        }))
    } else {
        Ok(None)
    }
}
