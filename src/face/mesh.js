export function meshView(canvas) {
    const gl = canvas.getContext('webgl');
    if (!gl) throw Error('Enable WebGL to view the face.');

    function shader(kind, source) {
        const shader = gl.createShader(kind);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            throw Error(gl.getShaderInfoLog(shader));
        }
        return shader;
    }

    const program = gl.createProgram();
    gl.attachShader(program, shader(gl.VERTEX_SHADER, `
        attribute vec3 p;
        attribute vec3 n;
        uniform vec3 center;
        uniform vec3 scale;
        uniform float yaw;
        varying vec3 normal;
        void main() {
            vec3 v = p - center;
            float c = cos(yaw), s = sin(yaw);
            mat3 r = mat3(c,0.,s,0.,1.,0.,-s,0.,c);
            normal = r*n;
            gl_Position = vec4((r*v)*scale,1.);
        }
    `));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `
        precision mediump float;
        varying vec3 normal;
        void main() {
            float light = .32 + .68*max(dot(normalize(normal),normalize(vec3(-.4,.7,1.))),0.);
            gl_FragColor = vec4(vec3(.76,.80,.85)*light,1.);
        }
    `));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        throw Error(gl.getProgramInfoLog(program));
    }
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);

    const position = gl.createBuffer(), normalBuffer = gl.createBuffer(), elements = gl.createBuffer();
    for (const [name, buffer] of [['p', position], ['n', normalBuffer]]) {
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        const attribute = gl.getAttribLocation(program, name);
        gl.enableVertexAttribArray(attribute);
        gl.vertexAttribPointer(attribute, 3, gl.FLOAT, false, 0, 0);
    }
    const uniforms = Object.fromEntries(
        ['center', 'scale', 'yaw'].map(name => [name, gl.getUniformLocation(program, name)])
    );
    let indices, normals, center, height, uploaded;

    function scene(faces, reference) {
        indices = new Uint16Array(faces.flat());
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, elements);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
        normals = new Float32Array(reference.length);
        const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
        for (let i = 0; i < reference.length; i++) {
            const axis = i % 3;
            low[axis] = Math.min(low[axis], reference[i]);
            high[axis] = Math.max(high[axis], reference[i]);
        }
        center = low.map((x, axis) => (x + high[axis]) / 2);
        height = high[1] - low[1];
        uploaded = null;
    }

    function upload(points) {
        normals.fill(0);
        for (let i = 0; i < indices.length; i += 3) {
            const a = 3 * indices[i], b = 3 * indices[i+1], c = 3 * indices[i+2];
            const x = points[b] - points[a], y = points[b+1] - points[a+1], z = points[b+2] - points[a+2];
            const u = points[c] - points[a], v = points[c+1] - points[a+1], w = points[c+2] - points[a+2];
            const nx = y*w - z*v, ny = z*u - x*w, nz = x*v - y*u;
            normals[a] += nx; normals[a+1] += ny; normals[a+2] += nz;
            normals[b] += nx; normals[b+1] += ny; normals[b+2] += nz;
            normals[c] += nx; normals[c+1] += ny; normals[c+2] += nz;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, position);
        gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, normals, gl.DYNAMIC_DRAW);
        uploaded = points;
    }

    function draw(points, yaw = 0) {
        if (!indices || !points) return;
        if (points !== uploaded) upload(points);
        const width = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
        const rows = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
        if (canvas.width !== width || canvas.height !== rows) {
            canvas.width = width;
            canvas.height = rows;
        }
        gl.viewport(0, 0, width, rows);
        gl.clearColor(.12, .16, .21, 1);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform3fv(uniforms.center, center);
        gl.uniform3fv(uniforms.scale, [1.8 / height * rows / width, 1.8 / height, -1]);
        gl.uniform1f(uniforms.yaw, yaw);
        gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_SHORT, 0);
    }

    return {scene, draw};
}
