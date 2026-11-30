-- Trusted presentation only; untrusted report text cannot supply raw TeX.

function Table(el)
  local n = #el.colspecs
  local first = ''
  if el.head and el.head.rows and #el.head.rows > 0 then
    first = pandoc.utils.stringify(el.head.rows[1].cells[1].contents):lower()
  end
  local widths = nil
  if first:find('capability origin', 1, true) then widths = {.20,.23,.57}
  elseif n == 3 then widths = {.23,.30,.47}
  elseif n == 4 then widths = {.42,.18,.20,.20}
  elseif n == 5 then widths = {.34,.16,.16,.16,.18}
  elseif n == 6 then widths = {.30,.14,.14,.14,.14,.14}
  end
  if widths then
    for i=1,n do el.colspecs[i][2] = widths[i] end
  end
  local rows = el.bodies and el.bodies[1] and #el.bodies[1].body or 0
  if rows > 0 and rows <= 4 and n >= 4 then
    -- Compact quantitative tables fit as a unit; large narrative tables still
    -- paginate normally and repeat their headers.
    local height = 48 + rows * 38
    return {pandoc.RawBlock('latex', '\\reportneedspace{' .. height .. 'pt}'), el}
  end
  return el
end


function Div(el)
  if el.classes:includes('api-excerpt') then
    local blocks = pandoc.List({pandoc.RawBlock('latex', [=[\reportneedspace{60pt}]=])})
    blocks:extend(el.content)
    return blocks
  end
end

function Header(el)
  return {pandoc.RawBlock('latex', [=[\reportneedspace{]=] .. (el.level == 1 and '140' or '80') .. 'pt}'), el}
end
