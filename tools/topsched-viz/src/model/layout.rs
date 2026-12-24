//! Where each part of a cluster goes on screen.
//!
//! A [`Layout`] is made once for a topology and says, for each
//! [`Zoom`], where every cell is: a rectangle of character cells and
//! what it stands for. It knows nothing of what the cells show — that
//! is a [`Frame`](super::Frame)'s — and it is pure: the same topology
//! and the same width give the same layout, cell for cell, every time
//! and on every machine.
//!
//! # The zoom levels
//!
//! | Zoom | Cells | Groups |
//! | --- | --- | --- |
//! | [`Cluster`](Zoom::Cluster) | One for every NVLink domain. | A box for every *block*: the NVLink domains under one Leaf-level domain — a scalable unit, a rail group — titled with its name, `su0`. Blocks are in the order of their domains' IDs. |
//! | [`Domain`](Zoom::Domain) | One for every GPU of the chosen block: a row for every node, its GPUs in the order of their index on the node. | A box for every NVLink domain of the block, titled with its name, `su0/rack3`. Where every NVLink domain of the block is a single node, as on HGX, they share one box, titled with the block's name. |
//! | [`Node`](Zoom::Node) | One for every GPU of the chosen node, a row each, and beside it one for every NIC on the GPU's PCIe switch: its rail and its plane. | A box for every PCIe switch of the node, titled with its name. |
//!
//! A block is the Leaf-level domain an NVLink domain is under. A
//! topology need not have that level: an NVLink domain with no
//! Leaf-level domain above it is in the block of its parent domain.
//!
//! At Node zoom the NICs of a PCIe switch are dealt out over its GPUs'
//! rows in the order the topology lists them — by plane, then by ID —
//! the first to the first GPU, the second to the second, and round
//! again, so that every NIC has one cell. Which NIC a rank *uses* is
//! the scheduler's to say, and is in the allocation; the rows only
//! arrange what is on the switch.
//!
//! # Sizes
//!
//! Everything is counted in character cells, from the top left. A
//! cell is one row high. NVLink-domain and GPU cells are
//! [`CELL_WIDTH`] wide with a column between them; at Node zoom a GPU
//! cell is [`NODE_GPU_WIDTH`] wide and a NIC cell [`NIC_WIDTH`]. A
//! group's box has a border of one cell all round, with its title on
//! the top border.
//!
//! # Fitting a width
//!
//! Boxes are packed left to right, in order, a column apart, and a
//! row of boxes is ended where the next would pass the width asked
//! for. Widths are taken in steps of [`WIDTH_BUCKET`]: a layout is
//! made for the width rounded down to a multiple of it — and for
//! [`WIDTH_BUCKET`] if it is less — and kept, so that a terminal
//! dragged wider by a column does not have the cluster laid out again.
//! At Cluster zoom a block narrows its rows of cells to fit; at Domain
//! zoom a row is a node and is not broken, so a layout is wider than
//! was asked for where one node is. Its [`size`](ZoomLayout::size) is
//! always what it takes. The Node zoom is the same at any width.
//!
//! The Node zoom of every node is worked out when the layout is made.
//! The Cluster zoom and the Domain zoom of a block are worked out for
//! a width when it is first asked for, and kept from then on.
//!
//! A layout's coordinates are `u16`s: one of more than 65 535 rows is
//! cut off there.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use topsched_core::index::HealthView;
use topsched_core::model::ids::{DomainId, GpuId, NicId, NodeId};
use topsched_core::model::topology::TopologyLevel;
use topsched_core::topology::Topology;

/// The step widths are taken in: see
/// [the module documentation](self#fitting-a-width).
pub const WIDTH_BUCKET: u16 = 20;

/// The width of an NVLink-domain cell at Cluster zoom and of a GPU
/// cell at Domain zoom.
pub const CELL_WIDTH: u16 = 2;

/// The width of a GPU cell at Node zoom.
pub const NODE_GPU_WIDTH: u16 = 4;

/// The width of a NIC cell at Node zoom: room for `r12 p3`.
pub const NIC_WIDTH: u16 = 8;

/// The columns between two cells of a row, and between two boxes.
const GAP: u32 = 1;

/// The fewest cells a block's row has at Cluster zoom, where the
/// block has as many and the width allows.
const MIN_COLUMNS: u32 = 8;

/// A box is made wide enough for this much of its title.
const TITLE_FIT: u32 = 16;

/// The most characters of a row's label.
const LABEL_MAX: usize = 10;

/// Marks an entry of an index that has nothing to point to.
const NONE: u32 = u32::MAX;

/// How closely the cluster is looked at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Zoom {
    /// The whole cluster: a cell for every NVLink domain.
    Cluster,
    /// One block, by its domain: a cell for every GPU.
    Domain(DomainId),
    /// One node: a row for every GPU, with its NICs.
    Node(NodeId),
}

/// What a cell stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellTarget {
    /// An NVLink domain.
    NvlinkDomain(DomainId),
    /// A GPU.
    Gpu(GpuId),
    /// A NIC.
    Nic(NicId),
}

/// A cell: a rectangle of character cells, and what it stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CellPos {
    /// The column of its left edge.
    pub x: u16,
    /// The row of its top edge.
    pub y: u16,
    /// How many columns wide it is.
    pub w: u16,
    /// How many rows high it is: one.
    pub h: u16,
    /// What it stands for.
    pub target: CellTarget,
}

impl CellPos {
    /// Whether the character cell at column `x`, row `y` is in the
    /// cell.
    #[must_use]
    pub fn contains(&self, x: u16, y: u16) -> bool {
        (self.x..self.x.saturating_add(self.w)).contains(&x)
            && (self.y..self.y.saturating_add(self.h)).contains(&y)
    }
}

/// A box round a group of cells, with a title.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GroupBox {
    /// The column of its left border.
    pub x: u16,
    /// The row of its top border.
    pub y: u16,
    /// Its width, borders included.
    pub w: u16,
    /// Its height, borders included.
    pub h: u16,
    /// Its title: the name of the domain it is of.
    pub title: String,
    /// The domain it is of.
    pub domain: DomainId,
}

impl GroupBox {
    /// The title as it fits on the top border, between the corners.
    /// A title that is too long keeps its end, after a `~`: the end
    /// of a name is what tells it from its neighbours' —
    /// `su0/nvl0/node0/pcie3` from `su0/nvl0/node0/pcie2`.
    #[must_use]
    pub fn visible_title(&self) -> String {
        let room = usize::from(self.w).saturating_sub(2);
        let len = self.title.chars().count();
        if len <= room {
            return self.title.clone();
        }
        if room == 0 {
            return String::new();
        }
        let tail = self.title.chars().skip(len - (room - 1));
        std::iter::once('~').chain(tail).collect()
    }
}

/// The label of a row: a node's name at Domain zoom, a GPU's at Node
/// zoom.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Label {
    /// The column it begins at.
    pub x: u16,
    /// Its row.
    pub y: u16,
    /// The text.
    pub text: String,
}

/// The cluster at one zoom, laid out for one width.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZoomLayout {
    /// The zoom.
    pub zoom: Zoom,
    /// The width it was laid out for.
    pub max_width: u16,
    /// The cells, in the order of the groups and, within a group, row
    /// by row.
    pub cells: Vec<CellPos>,
    /// The boxes of the groups, in order.
    pub groups: Vec<GroupBox>,
    /// The labels of the rows.
    pub labels: Vec<Label>,
    /// How much room it takes: its width and its height.
    pub size: (u16, u16),
    /// The cells' indices, by row and then by column.
    by_position: Vec<u32>,
    /// The cells' indices, by what they stand for.
    by_target: Vec<u32>,
}

impl ZoomLayout {
    /// The cell at column `x`, row `y`, if there is one: what it
    /// stands for.
    #[must_use]
    pub fn hit_test(&self, x: u16, y: u16) -> Option<CellTarget> {
        // Every cell is one row high: the cells of row `y` are those
        // whose `y` it is.
        let cell = |index: &u32| &self.cells[*index as usize];
        let from = self.by_position.partition_point(|index| cell(index).y < y);
        let to = self.by_position.partition_point(|index| cell(index).y <= y);
        let row = &self.by_position[from..to];
        let after = row.partition_point(|index| cell(index).x <= x);
        let found = cell(row.get(after.checked_sub(1)?)?);
        found.contains(x, y).then_some(found.target)
    }

    /// The cell that stands for `target`, if the layout has one.
    #[must_use]
    pub fn position_of(&self, target: CellTarget) -> Option<CellPos> {
        let cell = |index: &u32| &self.cells[*index as usize];
        self.by_target
            .binary_search_by(|index| cell(index).target.cmp(&target))
            .ok()
            .map(|at| *cell(&self.by_target[at]))
    }

    /// The layout as a grid of plain characters, a line a row: `D` for
    /// the cells of an NVLink domain, `G` of a GPU and `N` of a NIC;
    /// `+`, `-` and `|` for the boxes, each with as much of its title
    /// as its top border has room for; and the labels as they are.
    /// Lines end where their last character is.
    #[must_use]
    pub fn debug_grid(&self) -> String {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let mut grid = vec![vec![' '; width]; height];
        let mut put = |x: usize, y: usize, c: char| {
            if let Some(cell) = grid.get_mut(y).and_then(|row| row.get_mut(x)) {
                *cell = c;
            }
        };
        for group in &self.groups {
            let (x, y) = (group.x as usize, group.y as usize);
            let (w, h) = (group.w as usize, group.h as usize);
            for dx in 0..w {
                let edge = dx == 0 || dx + 1 == w;
                put(x + dx, y, if edge { '+' } else { '-' });
                put(x + dx, y + h - 1, if edge { '+' } else { '-' });
            }
            for dy in 1..h.saturating_sub(1) {
                put(x, y + dy, '|');
                put(x + w - 1, y + dy, '|');
            }
            for (dx, c) in group.visible_title().chars().enumerate() {
                put(x + 1 + dx, y, c);
            }
        }
        for label in &self.labels {
            for (dx, c) in label.text.chars().enumerate() {
                put(label.x as usize + dx, label.y as usize, c);
            }
        }
        for cell in &self.cells {
            let c = match cell.target {
                CellTarget::NvlinkDomain(_) => 'D',
                CellTarget::Gpu(_) => 'G',
                CellTarget::Nic(_) => 'N',
            };
            for dy in 0..cell.h as usize {
                for dx in 0..cell.w as usize {
                    put(cell.x as usize + dx, cell.y as usize + dy, c);
                }
            }
        }
        let lines: Vec<String> = grid
            .into_iter()
            .map(|row| row.into_iter().collect::<String>().trim_end().to_owned())
            .collect();
        lines.join("\n")
    }
}

/// A block of the cluster: the NVLink domains under one Leaf-level
/// domain. See [the module documentation](self#the-zoom-levels).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// The domain the block is of: what [`Zoom::Domain`] takes.
    pub domain: DomainId,
    /// Its name: the domain's.
    pub title: String,
    /// Its NVLink domains, in the order of their IDs.
    pub nvlink_domains: Vec<DomainId>,
    /// Its nodes, NVLink domain by NVLink domain.
    pub nodes: Vec<NodeId>,
    /// How many GPUs it has.
    pub gpus: u32,
}

impl Block {
    /// The blocks of `topology`, in the order of their domains' IDs:
    /// for each NVLink domain the Leaf-level domain above it, or its
    /// parent where there is none.
    #[must_use]
    pub fn all(topology: &Topology) -> Vec<Self> {
        let mut members: BTreeMap<DomainId, Vec<DomainId>> = BTreeMap::new();
        for domain in topology.domains_at(TopologyLevel::NvlinkDomain) {
            let block = topology
                .ancestor(*domain, TopologyLevel::Leaf)
                .or_else(|| topology.domain(*domain).and_then(|found| found.parent()))
                .unwrap_or(*domain);
            members.entry(block).or_default().push(*domain);
        }
        members
            .into_iter()
            .map(|(domain, nvlink_domains)| {
                let nodes: Vec<NodeId> = nvlink_domains
                    .iter()
                    .flat_map(|member| topology.nodes_in(*member).iter().copied())
                    .collect();
                let gpus = nvlink_domains
                    .iter()
                    .map(|member| topology.gpus_in(*member).len() as u32)
                    .sum();
                Self {
                    domain,
                    title: topology
                        .domain(domain)
                        .map_or_else(String::new, |found| found.name().to_owned()),
                    nvlink_domains,
                    nodes,
                    gpus,
                }
            })
            .collect()
    }
}

/// A row of a group, before the group has a place.
#[derive(Debug, Default)]
struct RowDraft {
    label: Option<String>,
    /// Each cell's column within the group, its width and its target.
    cells: Vec<(u32, u16, CellTarget)>,
}

/// A group, before it has a place.
#[derive(Debug)]
struct GroupDraft {
    title: String,
    domain: DomainId,
    /// The width within its borders.
    inner: u32,
    rows: Vec<RowDraft>,
}

impl GroupDraft {
    fn width(&self) -> u32 {
        self.inner + 2
    }

    fn height(&self) -> u32 {
        self.rows.len() as u32 + 2
    }
}

fn chars(text: &str) -> u32 {
    u32::try_from(text.chars().count()).unwrap_or(u32::MAX)
}

fn clamp(value: u32) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}

/// The last part of a domain's name, a path: `node3` of
/// `su0/nvl3/node3`; its last [`LABEL_MAX`] characters if it is
/// longer.
fn short(name: &str) -> String {
    let last = name.rsplit('/').next().unwrap_or(name);
    let skip = last.chars().count().saturating_sub(LABEL_MAX);
    last.chars().skip(skip).collect()
}

/// The width of `count` cells of `width` in a row, a gap between them.
fn run(count: u32, width: u16) -> u32 {
    match count {
        0 => 0,
        count => count * (u32::from(width) + GAP) - GAP,
    }
}

/// Gives the groups their places — packed left to right into rows of
/// at most `max_width` columns, or one under the other if `max_width`
/// is 0 — and makes the layout of them.
fn assemble(zoom: Zoom, max_width: u16, pack_width: u32, drafts: Vec<GroupDraft>) -> ZoomLayout {
    let mut cells = Vec::new();
    let mut groups = Vec::with_capacity(drafts.len());
    let mut labels = Vec::new();
    let (mut x, mut y, mut row_height) = (0_u32, 0_u32, 0_u32);
    let (mut width, mut height) = (0_u32, 0_u32);
    for draft in drafts {
        let (w, h) = (draft.width(), draft.height());
        if x > 0 && x + w > pack_width {
            y += row_height;
            x = 0;
            row_height = 0;
        }
        for (place, row) in draft.rows.into_iter().enumerate() {
            let row_y = y + 1 + place as u32;
            if let Some(text) = row.label {
                labels.push(Label {
                    x: clamp(x + 1),
                    y: clamp(row_y),
                    text,
                });
            }
            for (dx, w, target) in row.cells {
                cells.push(CellPos {
                    x: clamp(x + 1 + dx),
                    y: clamp(row_y),
                    w,
                    h: 1,
                    target,
                });
            }
        }
        groups.push(GroupBox {
            x: clamp(x),
            y: clamp(y),
            w: clamp(w),
            h: clamp(h),
            title: draft.title,
            domain: draft.domain,
        });
        width = width.max(x + w);
        height = height.max(y + h);
        row_height = row_height.max(h);
        x += w + GAP;
    }
    let cell = |index: &u32| -> &CellPos { &cells[*index as usize] };
    let mut by_position: Vec<u32> = (0..cells.len() as u32).collect();
    by_position.sort_unstable_by_key(|index| (cell(index).y, cell(index).x));
    let mut by_target: Vec<u32> = (0..cells.len() as u32).collect();
    by_target.sort_unstable_by_key(|index| cell(index).target);
    ZoomLayout {
        zoom,
        max_width,
        cells,
        groups,
        labels,
        size: (clamp(width), clamp(height)),
        by_position,
        by_target,
    }
}

/// How many slots of [`WIDTH_BUCKET`] it takes to hold every width up
/// to the one at which `drafts` are all in one row.
fn slots_for(drafts: &[GroupDraft]) -> usize {
    let natural: u32 = drafts.iter().map(|draft| draft.width() + GAP).sum();
    let most = usize::from(u16::MAX / WIDTH_BUCKET);
    (natural / u32::from(WIDTH_BUCKET) + 1).clamp(1, most as u32) as usize
}

/// Where each part of a cluster goes on screen. See the
/// [module documentation](self).
pub struct Layout {
    topology: Arc<Topology>,
    blocks: Vec<Block>,
    /// Every NVLink domain, in the order of their IDs.
    nvlink: Vec<DomainId>,
    /// Per domain: its place in `nvlink`, or [`NONE`].
    nvlink_of_domain: Vec<u32>,
    /// Per GPU: the place of its NVLink domain in `nvlink`.
    gpu_nvlink: Vec<u32>,
    /// Per place in `nvlink`: the block it is in.
    block_of_nvlink: Vec<u32>,
    /// Per node: the block it is in, or [`NONE`].
    node_block: Vec<u32>,
    /// The health of the cluster with nothing known against it: what a
    /// frame starts from.
    health: HealthView,
    /// The Cluster zoom, by width slot.
    cluster: Vec<OnceLock<ZoomLayout>>,
    /// Per block: its Domain zoom, by width slot.
    domain: Vec<Vec<OnceLock<ZoomLayout>>>,
    /// Per node: its Node zoom.
    node: Vec<ZoomLayout>,
    /// What an unknown block or node is shown as: nothing.
    empty: ZoomLayout,
}

impl std::fmt::Debug for Layout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layout")
            .field("gpus", &self.topology.gpu_count())
            .field("nodes", &self.topology.node_count())
            .field("nvlink_domains", &self.nvlink.len())
            .field("blocks", &self.blocks.len())
            .finish_non_exhaustive()
    }
}

impl Layout {
    /// The layout of `topology`.
    #[must_use]
    pub fn new(topology: Arc<Topology>) -> Self {
        let nvlink: Vec<DomainId> = topology.domains_at(TopologyLevel::NvlinkDomain).to_vec();
        let mut nvlink_of_domain = vec![NONE; topology.domain_count()];
        for (place, domain) in nvlink.iter().enumerate() {
            nvlink_of_domain[domain.get() as usize] = place as u32;
        }
        let gpu_nvlink: Vec<u32> = topology
            .gpus()
            .map(|gpu| nvlink_of_domain[gpu.nvlink_domain.get() as usize])
            .collect();

        let blocks = Block::all(&topology);
        let mut block_of_nvlink = vec![NONE; nvlink.len()];
        for (index, block) in blocks.iter().enumerate() {
            for member in &block.nvlink_domains {
                let place = nvlink_of_domain[member.get() as usize];
                block_of_nvlink[place as usize] = index as u32;
            }
        }
        let node_block: Vec<u32> = topology
            .nodes()
            .map(|node| {
                topology
                    .ancestor(node.domain(), TopologyLevel::NvlinkDomain)
                    .map(|domain| nvlink_of_domain[domain.get() as usize])
                    .filter(|place| *place != NONE)
                    .map_or(NONE, |place| block_of_nvlink[place as usize])
            })
            .collect();

        let cluster_slots = slots_for(&cluster_drafts(&blocks, u32::MAX));
        let domain = blocks
            .iter()
            .map(|block| {
                let slots = slots_for(&domain_drafts(&topology, block));
                (0..slots).map(|_| OnceLock::new()).collect()
            })
            .collect();
        let node = topology
            .nodes()
            .map(|node| {
                let drafts = node_drafts(&topology, node.id());
                assemble(Zoom::Node(node.id()), 0, 0, drafts)
            })
            .collect();
        Self {
            health: HealthView::new(&topology),
            cluster: (0..cluster_slots).map(|_| OnceLock::new()).collect(),
            domain,
            node,
            empty: assemble(Zoom::Cluster, 0, 0, Vec::new()),
            blocks,
            nvlink,
            nvlink_of_domain,
            gpu_nvlink,
            block_of_nvlink,
            node_block,
            topology,
        }
    }

    /// The topology the layout is of.
    #[must_use]
    pub fn topology(&self) -> &Arc<Topology> {
        &self.topology
    }

    /// The blocks, in the order of their domains' IDs.
    #[must_use]
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// The block of the domain `domain`, if it is one.
    #[must_use]
    pub fn block(&self, domain: DomainId) -> Option<&Block> {
        self.blocks
            .binary_search_by_key(&domain, |block| block.domain)
            .ok()
            .map(|index| &self.blocks[index])
    }

    /// Every NVLink domain of the cluster, in the order of their IDs:
    /// the order of a frame's
    /// [aggregates](super::Frame::domains).
    #[must_use]
    pub fn nvlink_domains(&self) -> &[DomainId] {
        &self.nvlink
    }

    /// The place of `gpu`'s NVLink domain among the
    /// [NVLink domains](Self::nvlink_domains).
    pub(crate) fn nvlink_index_of_gpu(&self, gpu: usize) -> usize {
        self.gpu_nvlink[gpu] as usize
    }

    /// The health of the cluster with nothing known against it.
    pub(crate) fn clear_health(&self) -> &HealthView {
        &self.health
    }

    /// The zoom at which `target` has a cell: the Cluster zoom for an
    /// NVLink domain, the Domain zoom of its block for a GPU, the Node
    /// zoom of its node for a NIC. `None` for what the cluster does
    /// not have.
    #[must_use]
    pub fn zoom_of(&self, target: CellTarget) -> Option<Zoom> {
        match target {
            CellTarget::NvlinkDomain(domain) => {
                let place = *self.nvlink_of_domain.get(domain.get() as usize)?;
                (place != NONE).then_some(Zoom::Cluster)
            }
            CellTarget::Gpu(gpu) => {
                let place = *self.gpu_nvlink.get(gpu.get() as usize)?;
                let block = *self.block_of_nvlink.get(place as usize)?;
                Some(Zoom::Domain(self.blocks.get(block as usize)?.domain))
            }
            CellTarget::Nic(nic) => Some(Zoom::Node(self.topology.nic(nic)?.node())),
        }
    }

    /// The block the NVLink domain `domain` is in; `None` if the
    /// cluster has no such NVLink domain.
    #[must_use]
    pub fn block_of_nvlink_domain(&self, domain: DomainId) -> Option<DomainId> {
        let place = *self.nvlink_of_domain.get(domain.get() as usize)?;
        let block = *self.block_of_nvlink.get(place as usize)?;
        Some(self.blocks.get(block as usize)?.domain)
    }

    /// The block `node` is in, if it is in one: a node without GPUs
    /// may be under no NVLink domain.
    #[must_use]
    pub fn block_of_node(&self, node: NodeId) -> Option<DomainId> {
        let block = *self.node_block.get(node.get() as usize)?;
        Some(self.blocks.get(block as usize)?.domain)
    }

    /// Whether the cluster has what `zoom` is of: any cluster has a
    /// Cluster zoom, and a Domain or Node zoom for each of its blocks
    /// and nodes.
    #[must_use]
    pub fn has_zoom(&self, zoom: Zoom) -> bool {
        match zoom {
            Zoom::Cluster => true,
            Zoom::Domain(domain) => self.block(domain).is_some(),
            Zoom::Node(node) => self.topology.node(node).is_some(),
        }
    }

    /// The cluster at `zoom`, laid out for `max_width` columns, as far
    /// as that can be done: see
    /// [the module documentation](self#fitting-a-width). The layout of
    /// a block or a node the cluster does not have is empty.
    #[must_use]
    pub fn layout_for(&self, zoom: Zoom, max_width: u16) -> &ZoomLayout {
        let slot_of = |slots: usize| -> (usize, u16) {
            let slot = usize::from(max_width / WIDTH_BUCKET)
                .saturating_sub(1)
                .min(slots.saturating_sub(1));
            (slot, clamp((slot as u32 + 1) * u32::from(WIDTH_BUCKET)))
        };
        match zoom {
            Zoom::Cluster => {
                let (slot, width) = slot_of(self.cluster.len());
                self.cluster[slot].get_or_init(|| {
                    let drafts = cluster_drafts(&self.blocks, u32::from(width));
                    assemble(zoom, width, u32::from(width), drafts)
                })
            }
            Zoom::Domain(domain) => {
                let Ok(index) = self.blocks.binary_search_by_key(&domain, |b| b.domain) else {
                    return &self.empty;
                };
                let slots = &self.domain[index];
                let (slot, width) = slot_of(slots.len());
                slots[slot].get_or_init(|| {
                    let drafts = domain_drafts(&self.topology, &self.blocks[index]);
                    assemble(zoom, width, u32::from(width), drafts)
                })
            }
            Zoom::Node(node) => self.node.get(node.get() as usize).unwrap_or(&self.empty),
        }
    }

    /// What the cell at column `x`, row `y` stands for, at `zoom` laid
    /// out for `max_width` columns: `None` between cells, on a border
    /// and outside the layout.
    #[must_use]
    pub fn hit_test(&self, zoom: Zoom, max_width: u16, x: u16, y: u16) -> Option<CellTarget> {
        self.layout_for(zoom, max_width).hit_test(x, y)
    }

    /// Where the cell of `target` is, at `zoom` laid out for
    /// `max_width` columns: `None` if `target` has no cell at that
    /// zoom. [`zoom_of`](Self::zoom_of) says at which it has.
    #[must_use]
    pub fn position_of(&self, zoom: Zoom, max_width: u16, target: CellTarget) -> Option<CellPos> {
        self.layout_for(zoom, max_width).position_of(target)
    }

    /// The cluster at `zoom`, laid out for `max_width` columns, as a
    /// grid of plain characters: see [`ZoomLayout::debug_grid`].
    #[must_use]
    pub fn debug_grid(&self, zoom: Zoom, max_width: u16) -> String {
        self.layout_for(zoom, max_width).debug_grid()
    }
}

/// The groups of the Cluster zoom for a width: a box a block, its
/// NVLink domains in rows.
fn cluster_drafts(blocks: &[Block], max_width: u32) -> Vec<GroupDraft> {
    let pitch = u32::from(CELL_WIDTH) + GAP;
    // The most cells a row has room for, between the borders.
    let room = (max_width.saturating_sub(2).saturating_add(GAP) / pitch).max(1);
    blocks
        .iter()
        .map(|block| {
            let count = block.nvlink_domains.len() as u32;
            // As near a square as it comes, and no narrower than a
            // row of eight.
            let mut square = 1;
            while square * square < count {
                square += 1;
            }
            let columns = square.max(MIN_COLUMNS).min(count).min(room).max(1);
            let rows = block
                .nvlink_domains
                .chunks(columns as usize)
                .map(|chunk| RowDraft {
                    label: None,
                    cells: (0_u32..)
                        .zip(chunk)
                        .map(|(place, domain)| {
                            (place * pitch, CELL_WIDTH, CellTarget::NvlinkDomain(*domain))
                        })
                        .collect(),
                })
                .collect();
            let title = chars(&block.title)
                .min(TITLE_FIT)
                .min(max_width.saturating_sub(2));
            GroupDraft {
                title: block.title.clone(),
                domain: block.domain,
                inner: run(columns, CELL_WIDTH).max(title),
                rows,
            }
        })
        .collect()
}

/// The groups of the Domain zoom of `block`: a row a node, a cell a
/// GPU.
fn domain_drafts(topology: &Topology, block: &Block) -> Vec<GroupDraft> {
    let pitch = u32::from(CELL_WIDTH) + GAP;
    // The nodes of an NVLink domain that have GPUs, each with its
    // label.
    let rows_of = |domain: DomainId| -> Vec<(String, &[GpuId])> {
        topology
            .nodes_in(domain)
            .iter()
            .filter_map(|id| topology.node(*id))
            .filter(|node| !node.gpus().is_empty())
            .map(|node| {
                let name = topology
                    .domain(node.domain())
                    .map_or_else(String::new, |found| short(found.name()));
                (name, node.gpus())
            })
            .collect()
    };
    let draft = |title: String, domain: DomainId, nodes: Vec<(String, &[GpuId])>| {
        let gutter = nodes.iter().map(|(name, _)| chars(name)).max().unwrap_or(0) + 1;
        let widest = nodes.iter().map(|(_, gpus)| gpus.len() as u32).max();
        let rows = nodes
            .into_iter()
            .map(|(name, gpus)| RowDraft {
                label: Some(name),
                cells: (0_u32..)
                    .zip(gpus)
                    .map(|(place, gpu)| (gutter + place * pitch, CELL_WIDTH, CellTarget::Gpu(*gpu)))
                    .collect(),
            })
            .collect();
        GroupDraft {
            inner: (gutter + run(widest.unwrap_or(0), CELL_WIDTH))
                .max(chars(&title).min(TITLE_FIT)),
            title,
            domain,
            rows,
        }
    };
    let per_domain: Vec<(DomainId, Vec<_>)> = block
        .nvlink_domains
        .iter()
        .map(|domain| (*domain, rows_of(*domain)))
        .filter(|(_, nodes)| !nodes.is_empty())
        .collect();
    if per_domain.is_empty() {
        return Vec::new();
    }
    if per_domain.iter().all(|(_, nodes)| nodes.len() == 1) {
        // Every NVLink domain is one node: one box for the block.
        let nodes = per_domain
            .into_iter()
            .flat_map(|(_, nodes)| nodes)
            .collect();
        return vec![draft(block.title.clone(), block.domain, nodes)];
    }
    per_domain
        .into_iter()
        .map(|(domain, nodes)| {
            let title = topology
                .domain(domain)
                .map_or_else(String::new, |found| found.name().to_owned());
            draft(title, domain, nodes)
        })
        .collect()
}

/// The groups of the Node zoom of `node`: a box a PCIe switch, a row a
/// GPU, with the switch's NICs dealt out over the rows.
fn node_drafts(topology: &Topology, node: NodeId) -> Vec<GroupDraft> {
    let Some(node) = topology.node(node) else {
        return Vec::new();
    };
    // The PCIe switches that have something on them, in ID order.
    let mut switches: BTreeMap<DomainId, (Vec<GpuId>, Vec<NicId>)> = BTreeMap::new();
    for gpu in node.gpus() {
        if let Some(found) = topology.gpu(*gpu) {
            switches.entry(found.pcie_switch).or_default().0.push(*gpu);
        }
    }
    for nic in node.nics() {
        if let Some(found) = topology.nic(*nic) {
            switches
                .entry(found.pcie_switch())
                .or_default()
                .1
                .push(*nic);
        }
    }
    let nic_pitch = u32::from(NIC_WIDTH) + GAP;
    switches
        .into_iter()
        .map(|(switch, (gpus, mut nics))| {
            // As the topology lists a GPU's NICs: by plane, then by ID.
            nics.sort_by_key(|nic| (topology.nic(*nic).map(|found| found.plane()), *nic));
            let labels: Vec<String> = if gpus.is_empty() {
                vec!["-".to_owned()]
            } else {
                gpus.iter().map(|gpu| format!("gpu {gpu}")).collect()
            };
            let gutter = labels.iter().map(|label| chars(label)).max().unwrap_or(0) + 1;
            let gpu_room = u32::from(NODE_GPU_WIDTH) + GAP;
            let mut rows: Vec<RowDraft> = labels
                .into_iter()
                .enumerate()
                .map(|(place, label)| RowDraft {
                    label: Some(label),
                    cells: gpus
                        .get(place)
                        .map(|gpu| (gutter, NODE_GPU_WIDTH, CellTarget::Gpu(*gpu)))
                        .into_iter()
                        .collect(),
                })
                .collect();
            let count = rows.len();
            let mut dealt = vec![0_u32; count];
            for (place, nic) in nics.iter().enumerate() {
                let row = place % count;
                let dx = gutter + gpu_room + dealt[row] * nic_pitch;
                rows[row].cells.push((dx, NIC_WIDTH, CellTarget::Nic(*nic)));
                dealt[row] += 1;
            }
            let most = dealt.iter().copied().max().unwrap_or(0);
            let title = topology
                .domain(switch)
                .map_or_else(String::new, |found| found.name().to_owned());
            let cells = match most {
                0 => u32::from(NODE_GPU_WIDTH),
                most => gpu_room + run(most, NIC_WIDTH),
            };
            GroupDraft {
                inner: (gutter + cells).max(chars(&title).min(TITLE_FIT)),
                title,
                domain: switch,
                rows,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_that_does_not_fit_keeps_its_end() {
        let boxed = |w: u16, title: &str| GroupBox {
            x: 0,
            y: 0,
            w,
            h: 3,
            title: title.to_owned(),
            domain: DomainId::new(0),
        };
        assert_eq!(boxed(7, "su0").visible_title(), "su0");
        assert_eq!(boxed(5, "su0").visible_title(), "su0");
        assert_eq!(
            boxed(12, "su0/nvl0/node0/pcie3").visible_title(),
            "~de0/pcie3"
        );
        assert_eq!(boxed(3, "su0").visible_title(), "~");
        assert_eq!(boxed(2, "su0").visible_title(), "");
    }

    #[test]
    fn a_name_is_shortened_to_its_last_part() {
        assert_eq!(short("su0/nvl3/node3"), "node3");
        assert_eq!(short("t17"), "t17");
        assert_eq!(short("a/very-long-node-name"), "-node-name");
        assert_eq!(short(""), "");
    }

    #[test]
    fn a_run_of_cells_has_gaps_between_and_none_at_its_ends() {
        assert_eq!(run(0, 2), 0);
        assert_eq!(run(1, 2), 2);
        assert_eq!(run(8, 2), 23);
        assert_eq!(run(2, 8), 17);
    }

    fn draft(inner: u32, rows: usize) -> GroupDraft {
        GroupDraft {
            title: "t".into(),
            domain: DomainId::new(0),
            inner,
            rows: (0..rows).map(|_| RowDraft::default()).collect(),
        }
    }

    #[test]
    fn boxes_are_packed_into_rows_of_the_width() {
        // Three boxes of 10 columns: two fit 21 columns, with their
        // gap; the third starts a row under the taller of the two.
        let drafts = vec![draft(8, 1), draft(8, 3), draft(8, 1)];
        let layout = assemble(Zoom::Cluster, 21, 21, drafts);
        let places: Vec<(u16, u16, u16, u16)> = layout
            .groups
            .iter()
            .map(|group| (group.x, group.y, group.w, group.h))
            .collect();
        assert_eq!(places, [(0, 0, 10, 3), (11, 0, 10, 5), (0, 5, 10, 3)]);
        assert_eq!(layout.size, (21, 8));
        // One under the other at a width of nothing; and one that is
        // wider than the width is placed all the same.
        let stacked = assemble(Zoom::Cluster, 0, 0, vec![draft(8, 1), draft(30, 1)]);
        let places: Vec<(u16, u16)> = stacked.groups.iter().map(|g| (g.x, g.y)).collect();
        assert_eq!(places, [(0, 0), (0, 3)]);
        assert_eq!(stacked.size, (32, 6));
        // Nothing is nothing.
        let empty = assemble(Zoom::Cluster, 80, 80, Vec::new());
        assert_eq!(empty.size, (0, 0));
        assert_eq!(empty.hit_test(0, 0), None);
        assert_eq!(empty.debug_grid(), "");
    }

    #[test]
    fn slots_cover_every_width_up_to_one_row() {
        // Two boxes of 10 with their gaps: 22 columns, two slots.
        assert_eq!(slots_for(&[draft(8, 1), draft(8, 1)]), 2);
        assert_eq!(slots_for(&[]), 1);
        assert_eq!(slots_for(&[draft(8, 1)]), 1);
    }
}
