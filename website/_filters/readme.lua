-- Replace a div with class "readme" by sections of the repository README, so the text has one source. The div's
-- "sections" attribute lists the "## " headings to take, separated by "|". A missing section fails the render.
local function readme_blocks()
  local path = quarto.project.directory .. "/../README.md"
  local file = assert(io.open(path, "r"), "cannot open " .. path)
  local text = file:read("a")
  file:close()
  return pandoc.read(text, "gfm").blocks
end

local function section(blocks, title)
  local out = pandoc.List()
  local inside = false
  for _, block in ipairs(blocks) do
    if block.t == "Header" and block.level <= 2 then
      if inside then
        break
      end
      inside = block.level == 2 and pandoc.utils.stringify(block) == title
    end
    if inside then
      out:insert(block)
    end
  end
  if #out == 0 then
    error('README.md has no "## ' .. title .. '" section')
  end
  return out
end

function Div(div)
  if not div.classes:includes("readme") then
    return nil
  end
  local blocks = readme_blocks()
  local out = pandoc.List()
  for title in (div.attributes.sections or ""):gmatch("[^|]+") do
    out:extend(section(blocks, title))
  end
  return out
end
