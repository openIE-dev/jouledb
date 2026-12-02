//! `Umbra` / `Velox`-Style 512-Lane L1 Register-Compiled Vectorized Expression VM (`reg_expr_vm`).
//!
//! Literature foundation:
//! - Neumann & Freitag (*CIDR 2020*, **Umbra: A Disk-Based System with In-Memory Performance**):
//!   flying-start bytecode over flat SSA virtual registers before/without heavyweight LLVM JIT warmup.
//! - Pedreira et al. (*PVLDB 2022*, **Velox: Meta's Unified Execution Engine**):
//!   L1-resident 512-lane vector tiles, selection-vector predicate evaluation, and Common
//!   Subexpression Elimination (`CSE`) across multi-projection / multi-aggregate expressions
//!   (e.g. computing `l_extendedprice * (1.0 - l_discount)` once for both `sum_disc_price`
//!   and `sum_charge` in `TPC-H Q01`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// L1-cache-resident vector tile width (`512 × 8 B = 4 KiB` per register).
pub const REG_TILE_LEN: usize = 512;

/// High-level expression AST compiled into SSA virtual registers with CSE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RegExprAst {
    Col { name: String },
    Const { value: f64 },
    Neg { arg: Box<RegExprAst> },
    Add { left: Box<RegExprAst>, right: Box<RegExprAst> },
    Sub { left: Box<RegExprAst>, right: Box<RegExprAst> },
    Mul { left: Box<RegExprAst>, right: Box<RegExprAst> },
    Div { left: Box<RegExprAst>, right: Box<RegExprAst> },
}

/// Canonical structural key for exact Common Subexpression Elimination (`CSE`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum CseKey {
    Col(usize),
    Const(u64),
    Neg(u16),
    Add(u16, u16),
    Sub(u16, u16),
    Mul(u16, u16),
    Div(u16, u16),
    MulOneMinus(u16, u16),
    MulOnePlus(u16, u16),
}

/// Flat 3-address SSA register instruction (`0` operand stack pointer traffic).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RegVmInstr {
    /// `reg[dst] = cols[col_idx][row]`
    LoadCol { dst: u16, col_idx: u16 },
    /// `reg[dst] = f64::from_bits(bits)`
    LoadConst { dst: u16, bits: u64 },
    /// `reg[dst] = -reg[src]`
    Neg { dst: u16, src: u16 },
    /// `reg[dst] = reg[lhs] + reg[rhs]`
    Add { dst: u16, lhs: u16, rhs: u16 },
    /// `reg[dst] = reg[lhs] - reg[rhs]`
    Sub { dst: u16, lhs: u16, rhs: u16 },
    /// `reg[dst] = reg[lhs] * reg[rhs]`
    Mul { dst: u16, lhs: u16, rhs: u16 },
    /// `reg[dst] = if reg[rhs] != 0.0 { reg[lhs] / reg[rhs] } else { 0.0 }`
    DivSafe { dst: u16, lhs: u16, rhs: u16 },
    /// Peephole-fused `reg[dst] = reg[lhs] * (1.0 - reg[rhs])` (`TPC-H Q01/Q03/Q06/Q07/Q09/Q14/Q15`).
    MulOneMinus { dst: u16, lhs: u16, rhs: u16 },
    /// Peephole-fused `reg[dst] = reg[lhs] * (1.0 + reg[rhs])` (`TPC-H Q01` tax multiplier).
    MulOnePlus { dst: u16, lhs: u16, rhs: u16 },
}

/// Optional row-level numeric filter fused ahead of register evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RegVmFilter {
    Between { col_idx: u16, lo: f64, hi: f64 },
    Lt { col_idx: u16, bound: f64 },
    Le { col_idx: u16, bound: f64 },
    Gt { col_idx: u16, bound: f64 },
    Ge { col_idx: u16, bound: f64 },
}

/// Compiled SSA Register Program with CSE statistics and human-readable bytecode listing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledRegProgram {
    pub column_names: Vec<String>,
    pub instructions: Vec<RegVmInstr>,
    pub output_regs: Vec<u16>,
    pub output_aliases: Vec<String>,
    pub num_registers: usize,
    pub cse_hits: usize,
    pub fused_peepholes: usize,
    pub filters: Vec<RegVmFilter>,
}

/// Execution summary returned by `CompiledRegProgram::eval_aggregate_sum` and SQL `REG_VM_EVAL`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegVmEvalSummary {
    pub rows_input: usize,
    pub rows_selected: usize,
    pub tiles_processed: usize,
    pub num_registers: usize,
    pub instruction_count: usize,
    pub cse_hits: usize,
    pub fused_peepholes: usize,
    pub sums: Vec<f64>,
    pub output_aliases: Vec<String>,
    pub bytecode_listing: Vec<String>,
}

struct CompilerState {
    col_map: BTreeMap<String, u16>,
    col_names: Vec<String>,
    cse_map: BTreeMap<CseKey, u16>,
    instrs: Vec<RegVmInstr>,
    next_reg: u16,
    cse_hits: usize,
    fused_peepholes: usize,
}

impl CompilerState {
    fn new() -> Self {
        Self {
            col_map: BTreeMap::new(),
            col_names: Vec::new(),
            cse_map: BTreeMap::new(),
            instrs: Vec::new(),
            next_reg: 0,
            cse_hits: 0,
            fused_peepholes: 0,
        }
    }

    fn intern_col(&mut self, name: &str) -> Result<u16, String> {
        let key = name.trim().to_ascii_lowercase();
        if key.is_empty() {
            return Err("empty column name in RegExprAst".to_string());
        }
        if let Some(&idx) = self.col_map.get(&key) {
            return Ok(idx);
        }
        let idx = u16::try_from(self.col_names.len())
            .map_err(|_| "too many columns in RegExprProgram".to_string())?;
        self.col_names.push(key.clone());
        self.col_map.insert(key, idx);
        Ok(idx)
    }

    fn emit_cse(&mut self, key: CseKey, make: impl FnOnce(u16) -> RegVmInstr) -> Result<u16, String> {
        if let Some(&existing) = self.cse_map.get(&key) {
            self.cse_hits += 1;
            return Ok(existing);
        }
        let dst = self.next_reg;
        self.next_reg = self
            .next_reg
            .checked_add(1)
            .ok_or_else(|| "register overflow in RegExprVm".to_string())?;
        self.instrs.push(make(dst));
        self.cse_map.insert(key, dst);
        Ok(dst)
    }

    fn is_const_one(expr: &RegExprAst) -> bool {
        matches!(expr, RegExprAst::Const { value } if (*value - 1.0).abs() <= f64::EPSILON)
    }

    fn compile_expr(&mut self, expr: &RegExprAst) -> Result<u16, String> {
        match expr {
            RegExprAst::Col { name } => {
                let col_idx = self.intern_col(name)?;
                self.emit_cse(CseKey::Col(col_idx as usize), |dst| RegVmInstr::LoadCol {
                    dst,
                    col_idx,
                })
            }
            RegExprAst::Const { value } => {
                let bits = value.to_bits();
                self.emit_cse(CseKey::Const(bits), |dst| RegVmInstr::LoadConst { dst, bits })
            }
            RegExprAst::Neg { arg } => {
                let src = self.compile_expr(arg)?;
                self.emit_cse(CseKey::Neg(src), |dst| RegVmInstr::Neg { dst, src })
            }
            RegExprAst::Add { left, right } => {
                let l = self.compile_expr(left)?;
                let r = self.compile_expr(right)?;
                let (a, b) = if l <= r { (l, r) } else { (r, l) };
                self.emit_cse(CseKey::Add(a, b), |dst| RegVmInstr::Add { dst, lhs: l, rhs: r })
            }
            RegExprAst::Sub { left, right } => {
                let l = self.compile_expr(left)?;
                let r = self.compile_expr(right)?;
                self.emit_cse(CseKey::Sub(l, r), |dst| RegVmInstr::Sub { dst, lhs: l, rhs: r })
            }
            RegExprAst::Mul { left, right } => {
                // Peephole 1: `lhs * (1.0 - x)` or `(1.0 - x) * rhs` -> `MulOneMinus`
                if let RegExprAst::Sub {
                    left: sl,
                    right: sr,
                } = right.as_ref()
                    && Self::is_const_one(sl)
                {
                    let lhs = self.compile_expr(left)?;
                    let rhs = self.compile_expr(sr)?;
                    let pre_hits = self.cse_hits;
                    let reg = self.emit_cse(CseKey::MulOneMinus(lhs, rhs), |dst| {
                        RegVmInstr::MulOneMinus { dst, lhs, rhs }
                    })?;
                    if self.cse_hits == pre_hits {
                        self.fused_peepholes += 1;
                    }
                    return Ok(reg);
                }
                if let RegExprAst::Sub {
                    left: sl,
                    right: sr,
                } = left.as_ref()
                    && Self::is_const_one(sl)
                {
                    let lhs = self.compile_expr(right)?;
                    let rhs = self.compile_expr(sr)?;
                    let pre_hits = self.cse_hits;
                    let reg = self.emit_cse(CseKey::MulOneMinus(lhs, rhs), |dst| {
                        RegVmInstr::MulOneMinus { dst, lhs, rhs }
                    })?;
                    if self.cse_hits == pre_hits {
                        self.fused_peepholes += 1;
                    }
                    return Ok(reg);
                }
                // Peephole 2: `lhs * (1.0 + x)` or `lhs * (x + 1.0)` -> `MulOnePlus`
                if let RegExprAst::Add {
                    left: al,
                    right: ar,
                } = right.as_ref()
                {
                    if Self::is_const_one(al) {
                        let lhs = self.compile_expr(left)?;
                        let rhs = self.compile_expr(ar)?;
                        let pre_hits = self.cse_hits;
                        let reg = self.emit_cse(CseKey::MulOnePlus(lhs, rhs), |dst| {
                            RegVmInstr::MulOnePlus { dst, lhs, rhs }
                        })?;
                        if self.cse_hits == pre_hits {
                            self.fused_peepholes += 1;
                        }
                        return Ok(reg);
                    }
                    if Self::is_const_one(ar) {
                        let lhs = self.compile_expr(left)?;
                        let rhs = self.compile_expr(al)?;
                        let pre_hits = self.cse_hits;
                        let reg = self.emit_cse(CseKey::MulOnePlus(lhs, rhs), |dst| {
                            RegVmInstr::MulOnePlus { dst, lhs, rhs }
                        })?;
                        if self.cse_hits == pre_hits {
                            self.fused_peepholes += 1;
                        }
                        return Ok(reg);
                    }
                }
                let l = self.compile_expr(left)?;
                let r = self.compile_expr(right)?;
                let (a, b) = if l <= r { (l, r) } else { (r, l) };
                self.emit_cse(CseKey::Mul(a, b), |dst| RegVmInstr::Mul { dst, lhs: l, rhs: r })
            }
            RegExprAst::Div { left, right } => {
                let l = self.compile_expr(left)?;
                let r = self.compile_expr(right)?;
                self.emit_cse(CseKey::Div(l, r), |dst| RegVmInstr::DivSafe {
                    dst,
                    lhs: l,
                    rhs: r,
                })
            }
        }
    }
}

impl RegExprAst {
    /// Parse an infix numeric expression string (e.g. `l_extendedprice * (1.0 - l_discount) * (1.0 + l_tax)`)
    /// into a `RegExprAst` with standard operator precedence (`+`/`-` < `*`/`/` < unary `-` < `(...)`).
    pub fn parse_infix(input: &str) -> Result<Self, String> {
        #[derive(Clone, Debug)]
        enum Tok {
            Ident(String),
            Num(f64),
            Plus,
            Minus,
            Star,
            Slash,
            LParen,
            RParen,
        }
        let mut toks = Vec::new();
        let bytes = input.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            match b {
                b'+' => {
                    toks.push(Tok::Plus);
                    i += 1;
                }
                b'-' => {
                    toks.push(Tok::Minus);
                    i += 1;
                }
                b'*' => {
                    toks.push(Tok::Star);
                    i += 1;
                }
                b'/' => {
                    toks.push(Tok::Slash);
                    i += 1;
                }
                b'(' => {
                    toks.push(Tok::LParen);
                    i += 1;
                }
                b')' => {
                    toks.push(Tok::RParen);
                    i += 1;
                }
                c if c.is_ascii_digit() || c == b'.' => {
                    let start = i;
                    i += 1;
                    while i < bytes.len()
                        && (bytes[i].is_ascii_digit()
                            || bytes[i] == b'.'
                            || bytes[i] == b'e'
                            || bytes[i] == b'E'
                            || ((bytes[i] == b'+' || bytes[i] == b'-')
                                && (bytes[i - 1] == b'e' || bytes[i - 1] == b'E')))
                    {
                        i += 1;
                    }
                    let s = &input[start..i];
                    let v = s
                        .parse::<f64>()
                        .map_err(|e| format!("invalid float literal '{s}': {e}"))?;
                    toks.push(Tok::Num(v));
                }
                c if c.is_ascii_alphabetic() || c == b'_' => {
                    let start = i;
                    i += 1;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    toks.push(Tok::Ident(input[start..i].to_string()));
                }
                other => {
                    return Err(format!(
                        "unexpected character '{}' in RegExprAst infix expression",
                        other as char
                    ));
                }
            }
        }

        fn parse_add(toks: &[Tok], pos: &mut usize) -> Result<RegExprAst, String> {
            let mut lhs = parse_mul(toks, pos)?;
            while let Some(tok) = toks.get(*pos) {
                match tok {
                    Tok::Plus => {
                        *pos += 1;
                        let rhs = parse_mul(toks, pos)?;
                        lhs = RegExprAst::Add {
                            left: Box::new(lhs),
                            right: Box::new(rhs),
                        };
                    }
                    Tok::Minus => {
                        *pos += 1;
                        let rhs = parse_mul(toks, pos)?;
                        lhs = RegExprAst::Sub {
                            left: Box::new(lhs),
                            right: Box::new(rhs),
                        };
                    }
                    _ => break,
                }
            }
            Ok(lhs)
        }

        fn parse_mul(toks: &[Tok], pos: &mut usize) -> Result<RegExprAst, String> {
            let mut lhs = parse_unary(toks, pos)?;
            while let Some(tok) = toks.get(*pos) {
                match tok {
                    Tok::Star => {
                        *pos += 1;
                        let rhs = parse_unary(toks, pos)?;
                        lhs = RegExprAst::Mul {
                            left: Box::new(lhs),
                            right: Box::new(rhs),
                        };
                    }
                    Tok::Slash => {
                        *pos += 1;
                        let rhs = parse_unary(toks, pos)?;
                        lhs = RegExprAst::Div {
                            left: Box::new(lhs),
                            right: Box::new(rhs),
                        };
                    }
                    _ => break,
                }
            }
            Ok(lhs)
        }

        fn parse_unary(toks: &[Tok], pos: &mut usize) -> Result<RegExprAst, String> {
            if matches!(toks.get(*pos), Some(Tok::Minus)) {
                *pos += 1;
                let inner = parse_unary(toks, pos)?;
                return Ok(RegExprAst::Neg {
                    arg: Box::new(inner),
                });
            }
            if matches!(toks.get(*pos), Some(Tok::Plus)) {
                *pos += 1;
                return parse_unary(toks, pos);
            }
            parse_atom(toks, pos)
        }

        fn parse_atom(toks: &[Tok], pos: &mut usize) -> Result<RegExprAst, String> {
            match toks.get(*pos) {
                Some(Tok::Num(v)) => {
                    let val = *v;
                    *pos += 1;
                    Ok(RegExprAst::Const { value: val })
                }
                Some(Tok::Ident(name)) => {
                    let n = name.clone();
                    *pos += 1;
                    Ok(RegExprAst::Col { name: n })
                }
                Some(Tok::LParen) => {
                    *pos += 1;
                    let inner = parse_add(toks, pos)?;
                    if !matches!(toks.get(*pos), Some(Tok::RParen)) {
                        return Err("expected closing ')' in RegExprAst".to_string());
                    }
                    *pos += 1;
                    Ok(inner)
                }
                other => Err(format!("unexpected token {other:?} in RegExprAst")),
            }
        }

        if toks.is_empty() {
            return Err("empty RegExprAst expression".to_string());
        }
        let mut pos = 0usize;
        let ast = parse_add(&toks, &mut pos)?;
        if pos != toks.len() {
            return Err(format!(
                "trailing tokens starting at {:?} in RegExprAst",
                toks.get(pos)
            ));
        }
        Ok(ast)
    }

    /// Parse semicolon-separated `[alias=]expr;...` output list.
    pub fn parse_named_outputs(spec: &str) -> Result<Vec<(String, Self)>, String> {
        let mut out = Vec::new();
        for (idx, part) in spec.split(';').enumerate() {
            let t = part.trim();
            if t.is_empty() {
                continue;
            }
            let (alias, rhs) = if let Some((a, b)) = t.split_once('=') {
                (a.trim().to_string(), b.trim())
            } else {
                (format!("expr_{idx}"), t)
            };
            out.push((alias, Self::parse_infix(rhs)?));
        }
        if out.is_empty() {
            return Err("no output expressions provided".to_string());
        }
        Ok(out)
    }

    /// Parse semicolon/comma-separated filter specs (`col:lo..hi`, `col<=v`, `col>=v`, `col<v`, `col>v`).
    pub fn parse_filter_specs(spec: &str) -> Result<Vec<(String, String, f64, Option<f64>)>, String> {
        let mut out = Vec::new();
        for part in spec.split([';', ',']) {
            let t = part.trim();
            if t.is_empty() {
                continue;
            }
            if let Some((col, rng)) = t.split_once(':')
                && let Some((lo_s, hi_s)) = rng.split_once("..")
            {
                let lo = lo_s
                    .trim()
                    .parse::<f64>()
                    .map_err(|e| format!("bad filter lo '{lo_s}': {e}"))?;
                let hi = hi_s
                    .trim()
                    .parse::<f64>()
                    .map_err(|e| format!("bad filter hi '{hi_s}': {e}"))?;
                out.push((col.trim().to_string(), "between".to_string(), lo, Some(hi)));
                continue;
            }
            for op in ["<=", ">=", "<", ">"] {
                if let Some((col, bound_s)) = t.split_once(op) {
                    let b = bound_s
                        .trim()
                        .parse::<f64>()
                        .map_err(|e| format!("bad filter bound '{bound_s}': {e}"))?;
                    out.push((col.trim().to_string(), op.to_string(), b, None));
                    break;
                }
            }
        }
        Ok(out)
    }
}

impl CompiledRegProgram {
    /// Compile one or more named output expressions into a single CSE-shared SSA register program.
    pub fn compile(
        outputs: &[(String, RegExprAst)],
        raw_filters: &[(String, String, f64, Option<f64>)],
    ) -> Result<Self, String> {
        if outputs.is_empty() {
            return Err("CompiledRegProgram requires at least 1 output expression".to_string());
        }
        let mut st = CompilerState::new();
        let mut filters = Vec::with_capacity(raw_filters.len());
        for (col, op, v1, v2) in raw_filters {
            let col_idx = st.intern_col(col)?;
            let flt = match op.trim().to_ascii_lowercase().as_str() {
                "between" => RegVmFilter::Between {
                    col_idx,
                    lo: *v1,
                    hi: v2.ok_or_else(|| "between filter requires upper bound".to_string())?,
                },
                "<" | "lt" => RegVmFilter::Lt {
                    col_idx,
                    bound: *v1,
                },
                "<=" | "le" => RegVmFilter::Le {
                    col_idx,
                    bound: *v1,
                },
                ">" | "gt" => RegVmFilter::Gt {
                    col_idx,
                    bound: *v1,
                },
                ">=" | "ge" => RegVmFilter::Ge {
                    col_idx,
                    bound: *v1,
                },
                other => return Err(format!("unsupported RegVmFilter op '{other}'")),
            };
            filters.push(flt);
        }
        let mut output_regs = Vec::with_capacity(outputs.len());
        let mut output_aliases = Vec::with_capacity(outputs.len());
        for (alias, ast) in outputs {
            let r = st.compile_expr(ast)?;
            output_regs.push(r);
            output_aliases.push(alias.clone());
        }
        Ok(Self {
            column_names: st.col_names,
            instructions: st.instrs,
            output_regs,
            output_aliases,
            num_registers: st.next_reg as usize,
            cse_hits: st.cse_hits,
            fused_peepholes: st.fused_peepholes,
            filters,
        })
    }

    /// Render deterministic SSA bytecode listing (`EXPLAIN REG_VM`).
    pub fn disassemble(&self) -> Vec<String> {
        let mut lines = Vec::with_capacity(self.filters.len() + self.instructions.len() + 1);
        for f in &self.filters {
            match *f {
                RegVmFilter::Between { col_idx, lo, hi } => {
                    let cname = self
                        .column_names
                        .get(col_idx as usize)
                        .map_or("?", String::as_str);
                    lines.push(format!("FILTER_BETWEEN {cname} [{lo}, {hi}]"));
                }
                RegVmFilter::Lt { col_idx, bound } => {
                    let cname = self
                        .column_names
                        .get(col_idx as usize)
                        .map_or("?", String::as_str);
                    lines.push(format!("FILTER_LT {cname} < {bound}"));
                }
                RegVmFilter::Le { col_idx, bound } => {
                    let cname = self
                        .column_names
                        .get(col_idx as usize)
                        .map_or("?", String::as_str);
                    lines.push(format!("FILTER_LE {cname} <= {bound}"));
                }
                RegVmFilter::Gt { col_idx, bound } => {
                    let cname = self
                        .column_names
                        .get(col_idx as usize)
                        .map_or("?", String::as_str);
                    lines.push(format!("FILTER_GT {cname} > {bound}"));
                }
                RegVmFilter::Ge { col_idx, bound } => {
                    let cname = self
                        .column_names
                        .get(col_idx as usize)
                        .map_or("?", String::as_str);
                    lines.push(format!("FILTER_GE {cname} >= {bound}"));
                }
            }
        }
        for ins in &self.instructions {
            let s = match *ins {
                RegVmInstr::LoadCol { dst, col_idx } => {
                    let cname = self
                        .column_names
                        .get(col_idx as usize)
                        .map_or("?", String::as_str);
                    format!("r{dst} = LOAD_COL {cname} (#{col_idx})")
                }
                RegVmInstr::LoadConst { dst, bits } => {
                    format!("r{dst} = LOAD_CONST {}", f64::from_bits(bits))
                }
                RegVmInstr::Neg { dst, src } => format!("r{dst} = NEG r{src}"),
                RegVmInstr::Add { dst, lhs, rhs } => format!("r{dst} = ADD r{lhs}, r{rhs}"),
                RegVmInstr::Sub { dst, lhs, rhs } => format!("r{dst} = SUB r{lhs}, r{rhs}"),
                RegVmInstr::Mul { dst, lhs, rhs } => format!("r{dst} = MUL r{lhs}, r{rhs}"),
                RegVmInstr::DivSafe { dst, lhs, rhs } => format!("r{dst} = DIV r{lhs}, r{rhs}"),
                RegVmInstr::MulOneMinus { dst, lhs, rhs } => {
                    format!("r{dst} = MUL_ONE_MINUS r{lhs} * (1.0 - r{rhs})")
                }
                RegVmInstr::MulOnePlus { dst, lhs, rhs } => {
                    format!("r{dst} = MUL_ONE_PLUS r{lhs} * (1.0 + r{rhs})")
                }
            };
            lines.push(s);
        }
        lines
    }

    /// Evaluate all outputs in 512-lane L1-resident vector tiles with selection-vector filtering,
    /// accumulating exact `SUM` per output expression.
    pub fn eval_aggregate_sum(&self, cols_by_name: &BTreeMap<String, Vec<f64>>) -> Result<RegVmEvalSummary, String> {
        let mut cols: Vec<&[f64]> = Vec::with_capacity(self.column_names.len());
        let mut n_rows: Option<usize> = None;
        for cname in &self.column_names {
            let slice = cols_by_name
                .get(cname)
                .ok_or_else(|| format!("missing input column '{cname}'"))?
                .as_slice();
            if let Some(expected) = n_rows {
                if slice.len() != expected {
                    return Err(format!(
                        "column '{cname}' length {} != expected {expected}",
                        slice.len()
                    ));
                }
            } else {
                n_rows = Some(slice.len());
            }
            cols.push(slice);
        }
        let total_rows = n_rows.unwrap_or(0);
        let mut regs: Vec<[f64; REG_TILE_LEN]> = vec![[0.0f64; REG_TILE_LEN]; self.num_registers];
        let mut sel = [0u16; REG_TILE_LEN];
        let mut sums = vec![0.0f64; self.output_regs.len()];
        let mut rows_selected = 0usize;
        let mut tiles_processed = 0usize;

        let mut base = 0usize;
        while base < total_rows {
            let tile_n = (total_rows - base).min(REG_TILE_LEN);
            tiles_processed += 1;

            // 1. Build active selection vector `[0..sel_len)` inside the 512-row tile.
            let sel_len = if self.filters.is_empty() {
                for (i, slot) in sel.iter_mut().enumerate().take(tile_n) {
                    *slot = i as u16;
                }
                tile_n
            } else {
                let mut cnt = 0usize;
                'row_flt: for i in 0..tile_n {
                    let row = base + i;
                    for f in &self.filters {
                        let pass = match *f {
                            RegVmFilter::Between { col_idx, lo, hi } => {
                                let v = cols[col_idx as usize][row];
                                v >= lo && v <= hi
                            }
                            RegVmFilter::Lt { col_idx, bound } => cols[col_idx as usize][row] < bound,
                            RegVmFilter::Le { col_idx, bound } => cols[col_idx as usize][row] <= bound,
                            RegVmFilter::Gt { col_idx, bound } => cols[col_idx as usize][row] > bound,
                            RegVmFilter::Ge { col_idx, bound } => cols[col_idx as usize][row] >= bound,
                        };
                        if !pass {
                            continue 'row_flt;
                        }
                    }
                    sel[cnt] = i as u16;
                    cnt += 1;
                }
                cnt
            };

            if sel_len == 0 {
                base += tile_n;
                continue;
            }
            rows_selected += sel_len;

            // 2. Execute each SSA register instruction tightly over `[0..sel_len)` (contiguous L1 lanes!).
            for ins in &self.instructions {
                match *ins {
                    RegVmInstr::LoadCol { dst, col_idx } => {
                        let src_col = &cols[col_idx as usize][base..base + tile_n];
                        let d = &mut regs[dst as usize];
                        if sel_len == tile_n {
                            d[..tile_n].copy_from_slice(src_col);
                        } else {
                            for k in 0..sel_len {
                                d[k] = src_col[sel[k] as usize];
                            }
                        }
                    }
                    RegVmInstr::LoadConst { dst, bits } => {
                        let v = f64::from_bits(bits);
                        regs[dst as usize][..sel_len].fill(v);
                    }
                    RegVmInstr::Neg { dst, src } => {
                        for k in 0..sel_len {
                            regs[dst as usize][k] = -regs[src as usize][k];
                        }
                    }
                    RegVmInstr::Add { dst, lhs, rhs } => {
                        for k in 0..sel_len {
                            regs[dst as usize][k] = regs[lhs as usize][k] + regs[rhs as usize][k];
                        }
                    }
                    RegVmInstr::Sub { dst, lhs, rhs } => {
                        for k in 0..sel_len {
                            regs[dst as usize][k] = regs[lhs as usize][k] - regs[rhs as usize][k];
                        }
                    }
                    RegVmInstr::Mul { dst, lhs, rhs } => {
                        for k in 0..sel_len {
                            regs[dst as usize][k] = regs[lhs as usize][k] * regs[rhs as usize][k];
                        }
                    }
                    RegVmInstr::DivSafe { dst, lhs, rhs } => {
                        for k in 0..sel_len {
                            let denom = regs[rhs as usize][k];
                            regs[dst as usize][k] = if denom != 0.0 {
                                regs[lhs as usize][k] / denom
                            } else {
                                0.0
                            };
                        }
                    }
                    RegVmInstr::MulOneMinus { dst, lhs, rhs } => {
                        for k in 0..sel_len {
                            regs[dst as usize][k] =
                                regs[lhs as usize][k] * (1.0 - regs[rhs as usize][k]);
                        }
                    }
                    RegVmInstr::MulOnePlus { dst, lhs, rhs } => {
                        for k in 0..sel_len {
                            regs[dst as usize][k] =
                                regs[lhs as usize][k] * (1.0 + regs[rhs as usize][k]);
                        }
                    }
                }
            }

            // 3. Horizontal SIMD-friendly reduction per output register.
            for (oi, &oreg) in self.output_regs.iter().enumerate() {
                let mut acc = 0.0f64;
                for &v in &regs[oreg as usize][..sel_len] {
                    acc += v;
                }
                sums[oi] += acc;
            }

            base += tile_n;
        }

        Ok(RegVmEvalSummary {
            rows_input: total_rows,
            rows_selected,
            tiles_processed,
            num_registers: self.num_registers,
            instruction_count: self.instructions.len(),
            cse_hits: self.cse_hits,
            fused_peepholes: self.fused_peepholes,
            sums,
            output_aliases: self.output_aliases.clone(),
            bytecode_listing: self.disassemble(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reg_vm_cse_and_fused_q01_peepholes() {
        let price = RegExprAst::Col {
            name: "l_extendedprice".to_string(),
        };
        let disc = RegExprAst::Col {
            name: "l_discount".to_string(),
        };
        let tax = RegExprAst::Col {
            name: "l_tax".to_string(),
        };
        let disc_price = RegExprAst::Mul {
            left: Box::new(price.clone()),
            right: Box::new(RegExprAst::Sub {
                left: Box::new(RegExprAst::Const { value: 1.0 }),
                right: Box::new(disc.clone()),
            }),
        };
        let charge = RegExprAst::Mul {
            left: Box::new(disc_price.clone()),
            right: Box::new(RegExprAst::Add {
                left: Box::new(RegExprAst::Const { value: 1.0 }),
                right: Box::new(tax),
            }),
        };
        let prog = CompiledRegProgram::compile(
            &[
                ("sum_base_price".to_string(), price),
                ("sum_disc_price".to_string(), disc_price),
                ("sum_charge".to_string(), charge),
            ],
            &[("l_discount".to_string(), "between".to_string(), 0.02, Some(0.08))],
        )
        .unwrap();

        assert!(prog.cse_hits >= 2, "expected CSE reuse of price and disc_price");
        assert_eq!(prog.fused_peepholes, 2, "expected MulOneMinus + MulOnePlus peepholes");

        let mut cols = BTreeMap::new();
        cols.insert(
            "l_extendedprice".to_string(),
            (0..1500).map(|i| 100.0 + (i % 50) as f64).collect(),
        );
        cols.insert(
            "l_discount".to_string(),
            (0..1500).map(|i| ((i % 10) as f64) * 0.01).collect(),
        );
        cols.insert(
            "l_tax".to_string(),
            (0..1500).map(|i| ((i % 5) as f64) * 0.02).collect(),
        );

        let res = prog.eval_aggregate_sum(&cols).unwrap();
        assert_eq!(res.rows_input, 1500);
        // i%10 in 2..=8 -> 7 out of every 10 rows = 1050 rows
        assert_eq!(res.rows_selected, 1050);

        let mut exact = [0.0f64; 3];
        for i in 0..1500 {
            let d = ((i % 10) as f64) * 0.01;
            if (0.02..=0.08).contains(&d) {
                let p = 100.0 + (i % 50) as f64;
                let t = ((i % 5) as f64) * 0.02;
                let dp = p * (1.0 - d);
                exact[0] += p;
                exact[1] += dp;
                exact[2] += dp * (1.0 + t);
            }
        }
        for k in 0..3 {
            assert!((res.sums[k] - exact[k]).abs() < 1e-6);
        }
    }
}
