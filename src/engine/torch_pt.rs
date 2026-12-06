//! A small reader for `torch.save` archives (a zip holding a pickle and the raw tensor storages),
//! enough for the VelvetVoice bundles: nested dicts, lists, strings, bytes, numbers and tensors.
//!
//! The pickle is interpreted, never executed: only the handful of globals that `torch.save`
//! writes for plain data and tensors are understood, and any other one is an error. So a
//! malicious file cannot run code, it can only fail to load.

use anyhow::{Context, Result, bail};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::rc::Rc;

/// The element type of a tensor storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F64,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl DType {
    fn from_storage_name(name: &str) -> Result<Self> {
        Ok(match name {
            "FloatStorage" => Self::F32,
            "DoubleStorage" => Self::F64,
            "HalfStorage" => Self::F16,
            "BFloat16Storage" => Self::BF16,
            "LongStorage" => Self::I64,
            "IntStorage" => Self::I32,
            "ShortStorage" => Self::I16,
            "CharStorage" => Self::I8,
            "ByteStorage" => Self::U8,
            "BoolStorage" => Self::Bool,
            other => bail!("unsupported tensor storage type torch.{other}"),
        })
    }

    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }
}

/// A tensor of the archive: where its elements are, not the elements themselves.
#[derive(Debug, Clone)]
pub struct TensorRef {
    pub dtype: DType,
    pub storage_key: String,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
}

impl TensorRef {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

pub type DictRef = Rc<RefCell<Vec<(Value, Value)>>>;
pub type ListRef = Rc<RefCell<Vec<Value>>>;

/// A Python value as the pickle builds it. Dicts and lists are shared, as in Python, because the
/// pickle memoizes them before filling them.
#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(ListRef),
    Tuple(Vec<Value>),
    Dict(DictRef),
    Tensor(TensorRef),
    Global(String, String),
    Storage { key: String, dtype: DType },
    Mark,
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }

    /// The entries of a dict with string keys, in order.
    pub fn dict_entries(&self) -> Result<Vec<(String, Value)>> {
        let Self::Dict(dict) = self else {
            bail!("expected a dict, found {}", self.kind())
        };
        dict.borrow()
            .iter()
            .map(|(k, v)| match k {
                Value::Str(k) => Ok((k.clone(), v.clone())),
                other => bail!("expected a string key, found {}", other.kind()),
            })
            .collect()
    }

    /// The value of `key` in a dict with string keys.
    pub fn get(&self, key: &str) -> Result<Value> {
        let Self::Dict(dict) = self else {
            bail!("expected a dict, found {}", self.kind())
        };
        dict.borrow()
            .iter()
            .find(|(k, _)| k.as_str() == Some(key))
            .map(|(_, v)| v.clone())
            .with_context(|| format!("missing key {key:?}"))
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "str",
            Self::Bytes(_) => "bytes",
            Self::List(_) => "list",
            Self::Tuple(_) => "tuple",
            Self::Dict(_) => "dict",
            Self::Tensor(_) => "tensor",
            Self::Global(..) => "global",
            Self::Storage { .. } => "storage",
            Self::Mark => "mark",
        }
    }

    /// Plain data as JSON: dicts with string keys, lists, tuples, strings, numbers and None.
    pub fn to_json(&self) -> Result<serde_json::Value> {
        Ok(match self {
            Self::None => serde_json::Value::Null,
            Self::Bool(b) => (*b).into(),
            Self::Int(i) => (*i).into(),
            Self::Float(f) => serde_json::Number::from_f64(*f)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
            Self::Str(s) => s.clone().into(),
            Self::List(items) => serde_json::Value::Array(
                items
                    .borrow()
                    .iter()
                    .map(Value::to_json)
                    .collect::<Result<_>>()?,
            ),
            Self::Tuple(items) => {
                serde_json::Value::Array(items.iter().map(Value::to_json).collect::<Result<_>>()?)
            }
            Self::Dict(_) => {
                let mut map = serde_json::Map::new();
                for (k, v) in self.dict_entries()? {
                    map.insert(k, v.to_json()?);
                }
                serde_json::Value::Object(map)
            }
            other => bail!("cannot convert a {} to JSON", other.kind()),
        })
    }
}

/// An opened archive: its pickled object and access to the tensor storages.
pub struct Archive {
    zip: zip::ZipArchive<std::io::BufReader<std::fs::File>>,
    prefix: String,
    storages: HashMap<String, Vec<u8>>,
}

impl Archive {
    /// Opens `path` and unpickles its object.
    pub fn open(path: &Path) -> Result<(Self, Value)> {
        let file =
            std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let mut zip = zip::ZipArchive::new(std::io::BufReader::new(file))
            .with_context(|| format!("{} is not a PyTorch archive", path.display()))?;
        let pickle_name = zip
            .file_names_raw()
            .map(|name| String::from_utf8_lossy(name).into_owned())
            .find(|name| name.ends_with("/data.pkl") || name == "data.pkl")
            .with_context(|| format!("{} has no data.pkl", path.display()))?;
        let prefix = pickle_name.trim_end_matches("data.pkl").to_string();
        if let Ok(mut entry) = zip.by_name(&format!("{prefix}byteorder")) {
            let mut order = String::new();
            entry.read_to_string(&mut order)?;
            if order.trim() != "little" {
                bail!("big-endian PyTorch archives are not supported")
            }
        }
        let mut pickle = Vec::new();
        zip.by_name(&pickle_name)?.read_to_end(&mut pickle)?;
        let value = Unpickler::new(&pickle).load()?;
        Ok((
            Self {
                zip,
                prefix,
                storages: HashMap::new(),
            },
            value,
        ))
    }

    fn storage(&mut self, key: &str) -> Result<&[u8]> {
        if !self.storages.contains_key(key) {
            let mut bytes = Vec::new();
            self.zip
                .by_name(&format!("{}data/{key}", self.prefix))
                .with_context(|| format!("missing tensor storage {key}"))?
                .read_to_end(&mut bytes)?;
            self.storages.insert(key.to_string(), bytes);
        }
        Ok(&self.storages[key])
    }

    /// Drops the cached storages, once every tensor has been read.
    pub fn release(&mut self) {
        self.storages.clear();
    }

    /// The elements of a tensor as little-endian bytes in row-major order.
    pub fn tensor_bytes(&mut self, tensor: &TensorRef) -> Result<Vec<u8>> {
        let size = tensor.dtype.size();
        let numel = tensor.numel();
        let storage = self.storage(&tensor.storage_key)?;
        let contiguous = {
            let mut expected = 1;
            let mut ok = true;
            for (&dim, &stride) in tensor.shape.iter().zip(&tensor.stride).rev() {
                if dim != 1 && stride != expected {
                    ok = false;
                    break;
                }
                expected *= dim;
            }
            ok
        };
        if contiguous {
            let start = tensor.offset * size;
            let end = start + numel * size;
            if end > storage.len() {
                bail!("tensor data out of the bounds of its storage")
            }
            return Ok(storage[start..end].to_vec());
        }
        // A strided view: gather the elements one by one.
        let mut out = Vec::with_capacity(numel * size);
        let mut index = vec![0usize; tensor.shape.len()];
        for _ in 0..numel {
            let element: usize = tensor.offset
                + index
                    .iter()
                    .zip(&tensor.stride)
                    .map(|(i, s)| i * s)
                    .sum::<usize>();
            let start = element * size;
            if start + size > storage.len() {
                bail!("tensor data out of the bounds of its storage")
            }
            out.extend_from_slice(&storage[start..start + size]);
            for d in (0..index.len()).rev() {
                index[d] += 1;
                if index[d] < tensor.shape[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        Ok(out)
    }

    /// A floating point tensor converted to f32.
    pub fn tensor_f32(&mut self, tensor: &TensorRef) -> Result<Vec<f32>> {
        let bytes = self.tensor_bytes(tensor)?;
        Ok(match tensor.dtype {
            DType::F32 => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            DType::F64 => bytes
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32)
                .collect(),
            DType::F16 => bytes
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            DType::BF16 => bytes
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            other => bail!("expected a floating point tensor, found {other:?}"),
        })
    }

    /// An integer tensor converted to i64.
    pub fn tensor_i64(&mut self, tensor: &TensorRef) -> Result<Vec<i64>> {
        let bytes = self.tensor_bytes(tensor)?;
        Ok(match tensor.dtype {
            DType::I64 => bytes
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            DType::I32 => bytes
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64)
                .collect(),
            DType::I16 => bytes
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as i64)
                .collect(),
            DType::I8 => bytes.iter().map(|&b| b as i8 as i64).collect(),
            DType::U8 | DType::Bool => bytes.iter().map(|&b| b as i64).collect(),
            other => bail!("expected an integer tensor, found {other:?}"),
        })
    }
}

/// The pickle virtual machine, restricted to data.
struct Unpickler<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<Value>,
    memo: HashMap<u32, Value>,
}

impl<'a> Unpickler<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            stack: Vec::new(),
            memo: HashMap::new(),
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("pickle overflow")?;
        if end > self.data.len() {
            bail!("truncated pickle")
        }
        let bytes = &self.data[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn line(&mut self) -> Result<String> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            bail!("truncated pickle")
        }
        let line = String::from_utf8_lossy(&self.data[start..self.pos]).into_owned();
        self.pos += 1;
        Ok(line)
    }

    fn pop(&mut self) -> Result<Value> {
        self.stack.pop().context("pickle stack underflow")
    }

    fn top(&mut self) -> Result<&mut Value> {
        self.stack.last_mut().context("pickle stack underflow")
    }

    /// The values above the topmost mark, which is removed.
    fn pop_mark(&mut self) -> Result<Vec<Value>> {
        let mark = self
            .stack
            .iter()
            .rposition(|v| matches!(v, Value::Mark))
            .context("pickle mark not found")?;
        let items = self.stack.split_off(mark + 1);
        self.stack.pop();
        Ok(items)
    }

    fn string(bytes: &[u8]) -> Result<Value> {
        Ok(Value::Str(
            std::str::from_utf8(bytes)
                .context("invalid UTF-8 in pickle")?
                .to_string(),
        ))
    }

    fn set_items(dict: &Value, items: Vec<Value>) -> Result<()> {
        let Value::Dict(dict) = dict else {
            bail!("SETITEMS on a {}", dict.kind())
        };
        let mut dict = dict.borrow_mut();
        let mut items = items.into_iter();
        while let (Some(k), Some(v)) = (items.next(), items.next()) {
            if let Some(entry) = dict.iter_mut().find(|(key, _)| same_key(key, &k)) {
                entry.1 = v;
            } else {
                dict.push((k, v));
            }
        }
        Ok(())
    }

    fn append_items(list: &Value, items: Vec<Value>) -> Result<()> {
        let Value::List(list) = list else {
            bail!("APPEND on a {}", list.kind())
        };
        list.borrow_mut().extend(items);
        Ok(())
    }

    fn call(callable: Value, args: Value) -> Result<Value> {
        let Value::Global(module, name) = &callable else {
            bail!("cannot call a {}", callable.kind())
        };
        let args = match args {
            Value::Tuple(args) => args,
            other => bail!("call arguments must be a tuple, found {}", other.kind()),
        };
        match (module.as_str(), name.as_str()) {
            ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
                let (key, dtype) = match args.first() {
                    Some(Value::Storage { key, dtype }) => (key.clone(), *dtype),
                    _ => bail!("tensor without a storage"),
                };
                let offset = args
                    .get(1)
                    .and_then(Value::as_int)
                    .context("tensor offset")?;
                let dims = |v: Option<&Value>| -> Result<Vec<usize>> {
                    match v {
                        Some(Value::Tuple(items)) => items
                            .iter()
                            .map(|i| i.as_int().map(|i| i as usize).context("tensor dim"))
                            .collect(),
                        _ => bail!("tensor shape must be a tuple"),
                    }
                };
                let shape = dims(args.get(2))?;
                let stride = dims(args.get(3))?;
                if shape.len() != stride.len() {
                    bail!("tensor shape and stride differ in rank")
                }
                Ok(Value::Tensor(TensorRef {
                    dtype,
                    storage_key: key,
                    offset: offset as usize,
                    shape,
                    stride,
                }))
            }
            ("torch._utils", "_rebuild_parameter")
            | ("torch._utils", "_rebuild_parameter_with_state") => {
                args.into_iter().next().context("parameter without data")
            }
            ("collections", "OrderedDict") | ("builtins", "dict") => {
                let dict = Value::Dict(Rc::new(RefCell::new(Vec::new())));
                if let Some(Value::List(pairs)) = args.first() {
                    for pair in pairs.borrow().iter() {
                        if let Value::Tuple(kv) = pair
                            && kv.len() == 2
                        {
                            Self::set_items(&dict, kv.clone())?;
                        }
                    }
                }
                Ok(dict)
            }
            ("_codecs", "encode") => {
                // Protocol 2 pickles bytes as `_codecs.encode(text, "latin1")`.
                let text = args
                    .first()
                    .and_then(Value::as_str)
                    .context("encode text")?;
                let encoding = args.get(1).and_then(Value::as_str).unwrap_or("utf-8");
                match encoding {
                    "latin1" | "latin-1" | "iso-8859-1" => Ok(Value::Bytes(
                        text.chars()
                            .map(|c| u8::try_from(c as u32).context("not latin-1"))
                            .collect::<Result<_>>()?,
                    )),
                    _ => Ok(Value::Bytes(text.as_bytes().to_vec())),
                }
            }
            ("builtins", "bytearray") | ("builtins", "bytes") => match args.first() {
                None => Ok(Value::Bytes(Vec::new())),
                Some(Value::Bytes(b)) => Ok(Value::Bytes(b.clone())),
                Some(other) => bail!("cannot make bytes from a {}", other.kind()),
            },
            _ => bail!("the archive calls {module}.{name}, which is not plain data"),
        }
    }

    fn load(mut self) -> Result<Value> {
        loop {
            let op = self.u8()?;
            match op {
                0x80 => {
                    self.u8()?; // PROTO
                }
                0x95 => {
                    self.u64()?; // FRAME
                }
                b'.' => return self.pop(), // STOP
                b'(' => self.stack.push(Value::Mark),
                b'N' => self.stack.push(Value::None),
                0x88 => self.stack.push(Value::Bool(true)),
                0x89 => self.stack.push(Value::Bool(false)),
                b'J' => {
                    let v = self.u32()? as i32;
                    self.stack.push(Value::Int(v as i64));
                }
                b'K' => {
                    let v = self.u8()?;
                    self.stack.push(Value::Int(v as i64));
                }
                b'M' => {
                    let v = self.u16()?;
                    self.stack.push(Value::Int(v as i64));
                }
                0x8a => {
                    // LONG1: little-endian two's complement.
                    let n = self.u8()? as usize;
                    let bytes = self.take(n)?;
                    if n > 8 {
                        bail!("integer too large in pickle")
                    }
                    let mut buf = if bytes.last().is_some_and(|b| b & 0x80 != 0) {
                        [0xffu8; 8]
                    } else {
                        [0u8; 8]
                    };
                    buf[..n].copy_from_slice(bytes);
                    self.stack.push(Value::Int(i64::from_le_bytes(buf)));
                }
                b'G' => {
                    let v = f64::from_be_bytes(self.take(8)?.try_into().unwrap());
                    self.stack.push(Value::Float(v));
                }
                b'X' => {
                    let n = self.u32()? as usize;
                    let s = Self::string(self.take(n)?)?;
                    self.stack.push(s);
                }
                0x8c => {
                    let n = self.u8()? as usize;
                    let s = Self::string(self.take(n)?)?;
                    self.stack.push(s);
                }
                0x8d => {
                    let n = self.u64()? as usize;
                    let s = Self::string(self.take(n)?)?;
                    self.stack.push(s);
                }
                b'B' => {
                    let n = self.u32()? as usize;
                    let b = self.take(n)?.to_vec();
                    self.stack.push(Value::Bytes(b));
                }
                b'C' => {
                    let n = self.u8()? as usize;
                    let b = self.take(n)?.to_vec();
                    self.stack.push(Value::Bytes(b));
                }
                0x8e => {
                    let n = self.u64()? as usize;
                    let b = self.take(n)?.to_vec();
                    self.stack.push(Value::Bytes(b));
                }
                b'}' => self
                    .stack
                    .push(Value::Dict(Rc::new(RefCell::new(Vec::new())))),
                b']' => self
                    .stack
                    .push(Value::List(Rc::new(RefCell::new(Vec::new())))),
                b')' => self.stack.push(Value::Tuple(Vec::new())),
                b'd' => {
                    let items = self.pop_mark()?;
                    let dict = Value::Dict(Rc::new(RefCell::new(Vec::new())));
                    Self::set_items(&dict, items)?;
                    self.stack.push(dict);
                }
                b'l' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::List(Rc::new(RefCell::new(items))));
                }
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::Tuple(items));
                }
                0x85 => {
                    let a = self.pop()?;
                    self.stack.push(Value::Tuple(vec![a]));
                }
                0x86 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(Value::Tuple(vec![a, b]));
                }
                0x87 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(Value::Tuple(vec![a, b, c]));
                }
                b'a' => {
                    let v = self.pop()?;
                    let list = self.top()?.clone();
                    Self::append_items(&list, vec![v])?;
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    let list = self.top()?.clone();
                    Self::append_items(&list, items)?;
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    let dict = self.top()?.clone();
                    Self::set_items(&dict, vec![k, v])?;
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    let dict = self.top()?.clone();
                    Self::set_items(&dict, items)?;
                }
                b'q' => {
                    let i = self.u8()? as u32;
                    let v = self.top()?.clone();
                    self.memo.insert(i, v);
                }
                b'r' => {
                    let i = self.u32()?;
                    let v = self.top()?.clone();
                    self.memo.insert(i, v);
                }
                0x94 => {
                    let i = self.memo.len() as u32;
                    let v = self.top()?.clone();
                    self.memo.insert(i, v);
                }
                b'h' => {
                    let i = self.u8()? as u32;
                    let v = self.memo.get(&i).context("bad memo reference")?.clone();
                    self.stack.push(v);
                }
                b'j' => {
                    let i = self.u32()?;
                    let v = self.memo.get(&i).context("bad memo reference")?.clone();
                    self.stack.push(v);
                }
                b'0' => {
                    self.pop()?;
                }
                b'1' => {
                    self.pop_mark()?;
                }
                b'2' => {
                    let v = self.top()?.clone();
                    self.stack.push(v);
                }
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    self.stack.push(Value::Global(module, name));
                }
                0x93 => {
                    let name = self.pop()?;
                    let module = self.pop()?;
                    match (module, name) {
                        (Value::Str(module), Value::Str(name)) => {
                            self.stack.push(Value::Global(module, name))
                        }
                        _ => bail!("STACK_GLOBAL needs two strings"),
                    }
                }
                b'R' => {
                    let args = self.pop()?;
                    let callable = self.pop()?;
                    let value = Self::call(callable, args)?;
                    self.stack.push(value);
                }
                b'b' => {
                    // BUILD sets attributes (such as the `_metadata` of a state dict), which
                    // carry nothing the model needs.
                    self.pop()?;
                    self.top()?;
                }
                b'Q' => {
                    let pid = self.pop()?;
                    let Value::Tuple(pid) = pid else {
                        bail!("persistent id must be a tuple")
                    };
                    if pid.first().and_then(Value::as_str) != Some("storage") {
                        bail!("unsupported persistent id")
                    }
                    let dtype = match pid.get(1) {
                        Some(Value::Global(module, name)) if module == "torch" => {
                            DType::from_storage_name(name)?
                        }
                        _ => bail!("unsupported storage type in persistent id"),
                    };
                    let key = match pid.get(2) {
                        Some(Value::Str(key)) => key.clone(),
                        Some(Value::Int(key)) => key.to_string(),
                        _ => bail!("storage key must be a string"),
                    };
                    self.stack.push(Value::Storage { key, dtype });
                }
                0x8f => self
                    .stack
                    .push(Value::List(Rc::new(RefCell::new(Vec::new())))),
                0x90 => {
                    let items = self.pop_mark()?;
                    let set = self.top()?.clone();
                    Self::append_items(&set, items)?;
                }
                other => bail!("unsupported pickle opcode 0x{other:02x}"),
            }
        }
    }
}

fn same_key(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Str(a), Value::Str(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `pickle.dumps({"a": [1, -2, 2.5, "x", None, True, (3, 4)], "b": b"\x00\xff",
    /// "big": 1 << 40, "od": OrderedDict(w=1), "u": "é"}, protocol=2)`
    const PICKLE: &[u8] = &[
        128, 2, 125, 113, 0, 40, 88, 1, 0, 0, 0, 97, 113, 1, 93, 113, 2, 40, 75, 1, 74, 254, 255,
        255, 255, 71, 64, 4, 0, 0, 0, 0, 0, 0, 88, 1, 0, 0, 0, 120, 113, 3, 78, 136, 75, 3, 75, 4,
        134, 113, 4, 101, 88, 1, 0, 0, 0, 98, 113, 5, 99, 95, 99, 111, 100, 101, 99, 115, 10, 101,
        110, 99, 111, 100, 101, 10, 113, 6, 88, 3, 0, 0, 0, 0, 195, 191, 113, 7, 88, 6, 0, 0, 0,
        108, 97, 116, 105, 110, 49, 113, 8, 134, 113, 9, 82, 113, 10, 88, 3, 0, 0, 0, 98, 105, 103,
        113, 11, 138, 6, 0, 0, 0, 0, 0, 1, 88, 2, 0, 0, 0, 111, 100, 113, 12, 99, 99, 111, 108,
        108, 101, 99, 116, 105, 111, 110, 115, 10, 79, 114, 100, 101, 114, 101, 100, 68, 105, 99,
        116, 10, 113, 13, 41, 82, 113, 14, 88, 1, 0, 0, 0, 119, 113, 15, 75, 1, 115, 88, 1, 0, 0,
        0, 117, 113, 16, 88, 2, 0, 0, 0, 195, 169, 113, 17, 117, 46,
    ];

    #[test]
    fn plain_data_unpickles_like_python() {
        let value = Unpickler::new(PICKLE).load().unwrap();
        assert_eq!(
            value.get("a").unwrap().to_json().unwrap(),
            serde_json::json!([1, -2, 2.5, "x", null, true, [3, 4]])
        );
        match value.get("b").unwrap() {
            Value::Bytes(b) => assert_eq!(b, vec![0, 255]),
            other => panic!("expected bytes, got {}", other.kind()),
        }
        assert_eq!(value.get("big").unwrap().as_int(), Some(1 << 40));
        assert_eq!(value.get("od").unwrap().get("w").unwrap().as_int(), Some(1));
        assert_eq!(value.get("u").unwrap().as_str(), Some("é"));
    }

    #[test]
    fn code_is_never_called() {
        // `os.system("true")`: GLOBAL os system, then REDUCE.
        let pickle = b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00true\x85R.";
        let error = Unpickler::new(pickle).load().unwrap_err();
        assert!(error.to_string().contains("not plain data"), "{error}");
    }
}
