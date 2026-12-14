-- Label AI-generated pages and pin them to the commit they describe.
--
-- A page with `provenance: ai` must also give `agent`, `source-branch` and `source-commit` (a full commit SHA). The
-- filter puts a banner at the top that says so and links to the source at that commit. Every page under reports/
-- must declare its provenance, so a report cannot be published without its banner.

local REPOSITORY = "https://github.com/JEHoctor/expectation-isotonic"

local function field(meta, name)
  local value = meta[name]
  if value == nil then
    error(quarto.doc.input_file .. ": AI pages need `" .. name .. "` in their front matter")
  end
  return pandoc.utils.stringify(value)
end

function Pandoc(doc)
  local meta = doc.meta
  if meta.provenance == nil then
    if quarto.doc.input_file:match("/reports/[^/]+$") and not quarto.doc.input_file:match("/reports/index%.qmd$") then
      error(quarto.doc.input_file .. ": reports need `provenance: ai` in their front matter")
    end
    return nil
  end
  local provenance = pandoc.utils.stringify(meta.provenance)
  if provenance ~= "ai" then
    error(quarto.doc.input_file .. ": unknown provenance `" .. provenance .. "`")
  end
  local agent = field(meta, "agent")
  local branch = field(meta, "source-branch")
  local commit = field(meta, "source-commit")
  if not commit:match("^%x+$") or #commit ~= 40 then
    error(quarto.doc.input_file .. ": `source-commit` must be a full 40-character commit SHA")
  end

  local banner = quarto.Callout({
    type = "warning",
    title = "AI-generated report",
    content = {
      pandoc.Para({
        pandoc.Str("Written by " .. agent .. " as exploratory research, and not reviewed in detail by the author. "),
        pandoc.Str("It describes the code at commit "),
        pandoc.Link(pandoc.Code(commit:sub(1, 7)), REPOSITORY .. "/tree/" .. commit),
        pandoc.Str(" on the "),
        pandoc.Code(branch),
        pandoc.Str(" branch, which may have changed since."),
      }),
    },
  })
  table.insert(doc.blocks, 1, banner)
  return doc
end
