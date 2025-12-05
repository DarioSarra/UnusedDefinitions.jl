"""
    UnusedDefinitions

Detect potentially unused code definitions and asset files in Julia projects.
Uses JuliaSyntax.jl (Julia's official parser, default since v1.10).

# Safety
Read-only static analysis. Parses code into inert SyntaxNode trees; nothing is executed.
"""
module UnusedDefinitions

using JuliaSyntax: parseall, SyntaxNode, kind, children, source_line, sourcetext
using JuliaSyntax: is_leaf, numchildren
using JuliaSyntax: @K_str

export find_unused_definitions, find_unused_assets

# Type aliases
const Definition = @NamedTuple{file::String, line::Int}
const UnusedEntry = @NamedTuple{name::String, file::String, line::Int}

#===========================================================================#
# find_unused_definitions
#===========================================================================#

"""
    find_unused_definitions(src_dir; max_file_size=10_000_000) -> NamedTuple

Scan Julia source files for function/type definitions that appear unused.

# Returns
- `unused`: Vector of `(name, file, line)` for candidate unused definitions
- `parse_errors`: Files that failed to parse
- `files_scanned`: Number of files processed

# Detected Definitions
`K"function"`, `K"="` (short-form), `K"struct"`, `K"abstract"`, `K"const"`
"""
function find_unused_definitions(src_dir::AbstractString; max_file_size::Int=10_000_000)
    src_dir = abspath(src_dir)
    isdir(src_dir) || throw(ArgumentError("Not a directory: $src_dir"))
    
    file_contents = Dict{String, String}()
    for (root, _, files) in walkdir(src_dir; follow_symlinks=false)
        startswith(abspath(root), src_dir) || continue
        for f in files
            endswith(f, ".jl") || continue
            path = joinpath(root, f)
            (try filesize(path) catch; typemax(Int) end) > max_file_size && continue
            content = try read(path, String) catch; continue end
            file_contents[path] = content
        end
    end
    
    definitions = Dict{String, Vector{Definition}}()
    parse_errors = String[]
    
    for (path, code) in file_contents
        tree = try
            parseall(SyntaxNode, code; filename=path)
        catch
            push!(parse_errors, path); continue
        end
        _extract_definitions!(definitions, tree, path)
    end
    
    names = [n for n in keys(definitions) if length(n) >= 3]
    usage_counts = Dict(n => 0 for n in names)
    for code in values(file_contents), name in names
        usage_counts[name] += _count_word(name, code)
    end
    
    unused = UnusedEntry[]
    for name in names
        sites = definitions[name]
        usage_counts[name] <= length(sites) || continue
        for site in sites
            push!(unused, (name=name, file=site.file, line=site.line))
        end
    end
    
    sort!(unused, by=x -> (x.file, x.line))
    return (unused=unused, parse_errors=parse_errors, files_scanned=length(file_contents))
end

#===========================================================================#
# find_unused_assets
#===========================================================================#

"""
    find_unused_assets(src_dir, assets_dir; max_file_size=10_000_000) -> NamedTuple

Scan Julia source for references to asset files; return unreferenced assets.

# Returns
- `unused`: Asset filenames not referenced in source
- `read_errors`: Source files that failed to read  
- `files_scanned`: Number of source files processed
- `assets_checked`: Number of assets checked

# Matching
Word-boundary detection on basename without extension. `config.toml` matches
only `"config"` as a whole word, not `"preconfig"`.

# Limitations
- Asset subdirectories not supported
- Dynamic filenames not detected
- Names < 3 chars skipped
"""
function find_unused_assets(
    src_dir::AbstractString,
    assets_dir::AbstractString;
    max_file_size::Int=10_000_000
)
    src_dir = abspath(src_dir)
    assets_dir = abspath(assets_dir)
    
    isdir(src_dir) || throw(ArgumentError("Not a directory: $src_dir"))
    isdir(assets_dir) || throw(ArgumentError("Not a directory: $assets_dir"))
    
    # Collect source files
    file_contents = Dict{String, String}()
    read_errors = String[]
    
    for (root, _, files) in walkdir(src_dir; follow_symlinks=false)
        startswith(abspath(root), src_dir) || continue
        for f in files
            endswith(f, ".jl") || continue
            path = joinpath(root, f)
            size = try filesize(path) catch; push!(read_errors, path); continue end
            size > max_file_size && continue
            content = try read(path, String) catch; push!(read_errors, path); continue end
            file_contents[path] = content
        end
    end
    
    all_code = join(values(file_contents), "\n")
    
    # Check assets
    assets = try readdir(assets_dir) catch
        throw(ArgumentError("Cannot read assets directory: $assets_dir"))
    end
    
    unused = String[]
    assets_checked = 0
    
    for asset in assets
        isfile(joinpath(assets_dir, asset)) || continue
        basename_no_ext = first(splitext(asset))
        length(basename_no_ext) < 3 && continue
        assets_checked += 1
        _count_word(basename_no_ext, all_code) == 0 && push!(unused, asset)
    end
    
    return (
        unused=unused,
        read_errors=read_errors,
        files_scanned=length(file_contents),
        assets_checked=assets_checked
    )
end

#===========================================================================#
# Internal: Definition Extraction
#===========================================================================#

function _extract_definitions!(defs::Dict, node::SyntaxNode, file::String)
    k = kind(node)
    
    name = if k == K"function"
        _extract_call_name(node)
    elseif k == K"=" && _is_call_like_lhs(node)
        _extract_call_name(node)
    elseif k == K"struct" || k == K"abstract"
        _extract_type_name(node)
    elseif k == K"const"
        _extract_const_name(node)
    else
        nothing
    end
    
    if name !== nothing
        push!(get!(defs, name, Definition[]), (file=file, line=source_line(node)))
    end
    
    is_leaf(node) || for child in children(node)
        _extract_definitions!(defs, child, file)
    end
    nothing
end

function _extract_call_name(node::SyntaxNode)
    numchildren(node) == 0 && return nothing
    sig = first(children(node))
    while kind(sig) == K"where"
        numchildren(sig) == 0 && return nothing
        sig = first(children(sig))
    end
    if kind(sig) == K"::"
        numchildren(sig) == 0 && return nothing
        sig = first(children(sig))
    end
    kind(sig) == K"call" || return nothing
    numchildren(sig) == 0 && return nothing
    name_node = first(children(sig))
    kind(name_node) == K"Identifier" ? String(sourcetext(name_node)) : nothing
end

function _is_call_like_lhs(node::SyntaxNode)
    numchildren(node) == 0 && return false
    lhs = first(children(node))
    while kind(lhs) == K"where"
        numchildren(lhs) == 0 && return false
        lhs = first(children(lhs))
    end
    kind(lhs) == K"call"
end

function _extract_type_name(node::SyntaxNode)
    for child in children(node)
        k = kind(child)
        k == K"Identifier" && return String(sourcetext(child))
        if k == K"curly" && numchildren(child) > 0
            fc = first(children(child))
            kind(fc) == K"Identifier" && return String(sourcetext(fc))
        end
        if k == K"<:"
            result = _extract_type_name(child)
            result !== nothing && return result
        end
    end
    nothing
end

function _extract_const_name(node::SyntaxNode)
    numchildren(node) == 0 && return nothing
    inner = first(children(node))
    kind(inner) == K"=" || return nothing
    numchildren(inner) == 0 && return nothing
    lhs = first(children(inner))
    kind(lhs) == K"Identifier" ? String(sourcetext(lhs)) : nothing
end

#===========================================================================#
# Internal: Word Matching
#===========================================================================#

function _count_word(word::AbstractString, text::AbstractString)
    count, i = 0, 1
    while (found = findnext(word, text, i)) !== nothing
        s, e = first(found), last(found)
        b_ok = s == 1 || !_is_ident_char(text[prevind(text, s)])
        a_ok = e == lastindex(text) || !_is_ident_char(text[nextind(text, e)])
        b_ok && a_ok && (count += 1)
        i = nextind(text, s)
    end
    count
end

_is_ident_char(c::Char) = isletter(c) || isdigit(c) || c == '_'

end # module
